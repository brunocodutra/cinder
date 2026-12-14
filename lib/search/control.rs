use crate::chess::{Move, Ply, Position};
use crate::search::{Attention, Depth, Limits, Nodes, Pv};
use crate::util::{Float, Num};
use crate::{nnue::Score, params::Params};
use std::ops::{Deref, Range};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Controls the search flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ControlFlow {
    /// Continue searching.
    Continue,
    /// Interrupt searching as soon as possible.
    Stop,
    /// Interrupt searching immediately.
    Abort,
}

/// The global search controller.
#[derive(Debug)]
pub struct GlobalControl {
    abort: AtomicBool,
    nodes: AtomicU64,
    timestamp: Instant,
    max_depth: Depth,
    max_nodes: u64,
    max_time: f32,
    target_time: f32,
}

impl GlobalControl {
    #[inline(always)]
    fn time_limit(pos: &Position, limits: Limits, overhead: Duration) -> Range<f32> {
        let overhead = overhead.as_secs_f32();
        let (clock, inc) = match limits.clock {
            None => return f32::INFINITY..f32::INFINITY,
            Some((clock, inc)) => (clock.max(inc).as_secs_f32(), inc.as_secs_f32()),
        };

        let gamma = *Params::moves_left(0);
        let delta = *Params::moves_left(1);
        let moves_left_recip = gamma.mul_add(pos.fullmove().cast(), delta);
        let time_per_move = moves_left_recip.min(1.0).lerp(inc, clock - overhead);
        time_per_move * Params::time_limits(0)..clock * Params::time_limits(1) - overhead
    }

    /// Sets up the controller for a new search.
    #[inline(always)]
    pub fn new(pos: &Position, limits: Limits, overhead: Duration) -> GlobalControl {
        let time_limit = Self::time_limit(pos, limits, overhead);

        GlobalControl {
            abort: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
            timestamp: Instant::now(),
            max_depth: limits.max_depth(),
            max_nodes: limits.max_nodes(),
            max_time: limits.max_time().as_secs_f32().min(time_limit.end),
            target_time: time_limit.start,
        }
    }

    /// Whether the search time is constrained by a game clock.
    #[inline(always)]
    pub fn has_clock(&self) -> bool {
        self.target_time.is_finite()
    }

    /// The time elapsed so far.
    #[inline(always)]
    pub fn elapsed(&self) -> Duration {
        self.timestamp.elapsed()
    }

    /// The number of nodes visited so far.
    #[inline(always)]
    pub fn visited(&self) -> u64 {
        self.nodes.load(Relaxed)
    }

    /// Interrupts an ongoing search.
    #[inline(always)]
    pub fn abort(&self) {
        self.abort.store(true, Relaxed);
    }
}

/// The active search controller.
#[derive(Debug)]
pub struct Active<'a> {
    global: &'a GlobalControl,
    attention: &'a mut Attention,
    last_pv: Pv<1>,
    score_trend: f32,
    peak_ply: Ply,
    elapsed: f32,
    global_nodes: u64,
    nodes: u64,
}

impl<'a> Active<'a> {
    const LAP: u64 = 1024;

    #[inline(always)]
    pub fn new(global: &'a GlobalControl, attention: &'a mut Attention) -> Self {
        Active {
            global,
            attention,
            last_pv: Pv::empty(Score::lower()),
            score_trend: f32::NAN,
            peak_ply: Ply::lower(),
            elapsed: 0.0,
            global_nodes: 0,
            nodes: 0,
        }
    }

    /// The largest ply reached.
    #[inline(always)]
    pub fn seldepth(&self) -> u16 {
        self.peak_ply.cast::<u16>() + 1
    }

    /// Whether the previous PV maintains.
    #[inline(always)]
    pub fn is_pv_stable(&self, pv: &Pv) -> bool {
        self.last_pv.head() == pv.head() && pv.score() >= self.last_pv.score()
    }

    /// The previous PV.
    #[inline(always)]
    pub fn last_pv(&self) -> Pv<1> {
        self.last_pv
    }

    /// Controls the flow when entering a new depth iteration.
    #[inline(always)]
    pub fn enter(&mut self, depth: Depth, pv: &Pv) -> ControlFlow {
        self.elapsed = self.elapsed().as_secs_f32();

        let score = pv.cast::<f32>();
        if self.score_trend.is_nan() {
            self.score_trend = score;
        } else {
            self.score_trend = Params::score_trend_inertia(0).lerp(self.score_trend, score);
        }

        let Some(head) = pv.head() else {
            return ControlFlow::Continue;
        };

        #[expect(clippy::if_same_then_else)]
        if self.abort.load(Relaxed) {
            return ControlFlow::Abort;
        } else if self.global_nodes + self.nodes % Self::LAP >= self.max_nodes {
            return ControlFlow::Abort;
        } else if self.elapsed >= self.max_time {
            return ControlFlow::Abort;
        } else if depth > self.max_depth {
            return ControlFlow::Stop;
        }

        let gamma = *Params::score_trend_scale(0);
        let delta = *Params::score_trend_scale(1);
        let diff = self.score_trend - score;
        let trend = diff.abs().mul_add(gamma, delta).recip().mul_add(diff, 1.0);

        let nodes = self.nodes.max(5000).cast::<f32>();
        let focus = Params::pv_focus_scale(0).mul_add(
            self.attention.nodes(head).cast::<f32>() / nodes,
            *Params::pv_focus_scale(1),
        );

        let stability = if self.last_pv.head().is_none() {
            1.0
        } else if self.is_pv_stable(pv) {
            *Params::pv_stability_scale(0)
        } else {
            *Params::pv_stability_scale(1)
        };

        self.last_pv = pv.truncate();
        if self.elapsed >= self.target_time * trend * focus * stability {
            ControlFlow::Stop
        } else {
            ControlFlow::Continue
        }
    }

    /// Controls the flow when visiting a new node.
    #[inline(always)]
    pub fn visit(&mut self, ply: Ply, pv: &Pv) -> ControlFlow {
        if ply > self.peak_ply {
            self.peak_ply = ply;
        }

        if self.nodes.is_multiple_of(Self::LAP) {
            self.elapsed = self.elapsed().as_secs_f32();
        }

        self.nodes += 1;
        if self.nodes.is_multiple_of(Self::LAP) {
            self.global_nodes = self.global.nodes.fetch_add(Self::LAP, Relaxed) + Self::LAP;
        }

        #[expect(clippy::if_same_then_else)]
        if pv.head().is_none() {
            ControlFlow::Continue
        } else if self.abort.load(Relaxed) {
            ControlFlow::Abort
        } else if self.global_nodes + self.nodes % Self::LAP >= self.max_nodes {
            ControlFlow::Abort
        } else if self.elapsed >= self.max_time {
            ControlFlow::Abort
        } else {
            ControlFlow::Continue
        }
    }
}

impl Deref for Active<'_> {
    type Target = GlobalControl;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.global
    }
}

/// The passive search controller.
#[derive(Debug)]
pub struct Passive<'a> {
    global: &'a GlobalControl,
    peak_ply: Ply,
    nodes: u64,
}

impl<'a> Passive<'a> {
    const LAP: u64 = 16384;

    #[inline(always)]
    pub fn new(global: &'a GlobalControl) -> Self {
        Passive {
            global,
            peak_ply: Ply::lower(),
            nodes: 0,
        }
    }

    #[inline(always)]
    pub fn seldepth(&self) -> u16 {
        self.peak_ply.cast::<u16>() + 1
    }

    #[inline(always)]
    pub fn visit(&mut self, ply: Ply, _: &Pv) -> ControlFlow {
        if ply > self.peak_ply {
            self.peak_ply = ply;
        }

        self.nodes += 1;
        if self.nodes.is_multiple_of(Self::LAP) {
            self.global.nodes.fetch_add(Self::LAP, Relaxed);
        }

        if self.abort.load(Relaxed) {
            ControlFlow::Abort
        } else {
            ControlFlow::Continue
        }
    }
}

impl Deref for Passive<'_> {
    type Target = GlobalControl;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.global
    }
}

/// The local search controller.
#[derive(Debug)]
pub enum LocalControl<'a> {
    Active(Active<'a>),
    Passive(Passive<'a>),
}

impl Deref for LocalControl<'_> {
    type Target = GlobalControl;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        match self {
            LocalControl::Active(ctrl) => ctrl,
            LocalControl::Passive(ctrl) => ctrl,
        }
    }
}

impl<'a> LocalControl<'a> {
    #[inline(always)]
    pub fn active(global: &'a GlobalControl, attention: &'a mut Attention) -> Self {
        LocalControl::Active(Active::new(global, attention))
    }

    #[inline(always)]
    pub fn passive(global: &'a GlobalControl) -> Self {
        LocalControl::Passive(Passive::new(global))
    }

    #[inline(always)]
    pub fn seldepth(&self) -> u16 {
        match self {
            LocalControl::Active(ctrl) => ctrl.seldepth(),
            LocalControl::Passive(ctrl) => ctrl.seldepth(),
        }
    }

    /// Whether the previous PV maintains.
    #[inline(always)]
    pub fn is_pv_stable(&self, pv: &Pv) -> bool {
        match self {
            LocalControl::Active(ctrl) => ctrl.is_pv_stable(pv),
            LocalControl::Passive(_) => true,
        }
    }

    /// The score of the PV at the previous depth entry.
    #[inline(always)]
    pub fn last_pv(&self) -> Pv<1> {
        match self {
            LocalControl::Active(ctrl) => ctrl.last_pv(),
            LocalControl::Passive(_) => Pv::empty(Score::lower()),
        }
    }

    /// The PV [`Attention`] statistics.
    #[inline(always)]
    pub fn attention(&mut self, head: Move) -> Option<NonNull<Nodes>> {
        match self {
            LocalControl::Active(ctrl) => Some(NonNull::from_mut(ctrl.attention.nodes(head))),
            LocalControl::Passive(_) => None,
        }
    }

    /// Controls the flow when entering a new depth iteration.
    #[inline(always)]
    pub fn enter(&mut self, depth: Depth, pv: &Pv) -> ControlFlow {
        match self {
            LocalControl::Active(ctrl) => ctrl.enter(depth, pv),
            LocalControl::Passive(_) => ControlFlow::Continue,
        }
    }

    /// Whether the search should expand a node.
    #[inline(always)]
    pub fn visit(&mut self, ply: Ply, pv: &Pv) -> ControlFlow {
        match self {
            LocalControl::Active(ctrl) => ctrl.visit(ply, pv),
            LocalControl::Passive(ctrl) => ctrl.visit(ply, pv),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nnue::Evaluator;
    use std::thread;
    use test_strategy::proptest;

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn global_measures_time_elapsed(pos: Evaluator, l: Limits) {
        let ctrl = GlobalControl::new(&pos, l, Duration::ZERO);
        let duration = Duration::from_millis(1);
        thread::sleep(duration);
        assert!(ctrl.elapsed() >= duration);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_visit_counts_nodes_visited(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        let mut attention = Attention::default();
        let mut active = Active::new(&global, &mut attention);
        assert_eq!(active.nodes, 0);
        assert_eq!(active.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(active.nodes, 1);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_enter_does_not_count_nodes_visited(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        let mut attention = Attention::default();
        let mut active = Active::new(&global, &mut attention);
        assert_eq!(active.nodes, 0);
        assert_eq!(active.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(active.nodes, 0);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_visit_counts_nodes_visited(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        let mut passive = Passive::new(&global);
        assert_eq!(passive.nodes, 0);
        assert_eq!(passive.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(passive.nodes, 1);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_enter_does_not_count_nodes_visited(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        let mut local = LocalControl::passive(&global);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        if let LocalControl::Passive(ctrl) = &local {
            assert_eq!(ctrl.nodes, 0);
        }
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_visit_aborts_if_time_is_up(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::time(Duration::ZERO), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_enter_aborts_if_time_is_up(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::time(Duration::ZERO), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_visit_continues_if_time_is_up(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::time(Duration::ZERO), o);
        let mut local = LocalControl::passive(&global);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_enter_continues_if_time_is_up(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::time(Duration::ZERO), o);
        let mut local = LocalControl::passive(&global);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_visit_continues_if_searched_for_sufficient_time(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let mut global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);
        global.max_time = f32::MAX;

        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_enter_stops_if_searched_for_sufficient_time(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let mut global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);
        global.max_time = f32::MAX;

        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.enter(d, &pv), ControlFlow::Stop);
        assert_eq!(local.enter(d, &pv), ControlFlow::Stop);
        assert_eq!(local.enter(d, &pv), ControlFlow::Stop);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_visit_continues_if_searched_for_sufficient_time(
        #[filter(#pos.ply() == 0)] pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let mut global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);
        global.max_time = f32::MAX;

        let mut local = LocalControl::passive(&global);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_enter_continues_if_searched_for_sufficient_time(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let mut global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);
        global.max_time = f32::MAX;

        let mut local = LocalControl::passive(&global);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_visit_stops_if_searched_for_too_long(
        #[filter(#pos.ply() == 0)] pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);

        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_enter_stops_if_searched_for_too_long(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);

        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_visit_continues_if_searched_for_too_long(
        #[filter(#pos.ply() == 0)] pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);

        let mut local = LocalControl::passive(&global);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_enter_continues_if_searched_for_too_long(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::clock(o, Duration::ZERO), o);

        let mut local = LocalControl::passive(&global);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_visit_continues_if_target_depth_is_reached(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::depth(Depth::lower()), o);
        let mut local = LocalControl::passive(&global);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_enter_continues_if_target_depth_is_reached(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::depth(Depth::lower()), o);
        let mut local = LocalControl::passive(&global);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_visit_continues_if_target_depth_is_reached(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::depth(Depth::lower()), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_visit_aborts_if_node_count_is_reached(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::nodes(0), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_enter_aborts_if_node_count_is_reached(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::nodes(0), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_visit_continues_if_node_count_is_reached(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::nodes(0), o);
        let mut local = LocalControl::passive(&global);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_enter_continues_if_node_count_is_reached(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::nodes(0), o);
        let mut local = LocalControl::passive(&global);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_visit_aborts_upon_request(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        global.abort();

        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_enter_aborts_upon_request(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        global.abort();

        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
        assert_eq!(local.enter(d, &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_visit_aborts_upon_request(
        pos: Evaluator,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        global.abort();

        let mut local = LocalControl::passive(&global);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Abort);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn passive_enter_continues_upon_request(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::none(), o);
        global.abort();

        let mut local = LocalControl::passive(&global);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_enter_stops_if_target_depth_is_reached(
        pos: Evaluator,
        d: Depth,
        o: Duration,
        #[filter(#pv.head().is_some())] pv: Pv,
    ) {
        let global = GlobalControl::new(&pos, Limits::depth(Depth::lower()), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.enter(d + 1, &pv), ControlFlow::Stop);
        assert_eq!(local.enter(d + 1, &pv), ControlFlow::Stop);
        assert_eq!(local.enter(d + 1, &pv), ControlFlow::Stop);
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn active_suspends_limits_while_empty_pv(d: Depth, pos: Evaluator, o: Duration, s: Score) {
        let pv = Pv::empty(s);

        let global = GlobalControl::new(&pos, Limits::time(Duration::ZERO), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);

        let global = GlobalControl::new(&pos, Limits::clock(Duration::ZERO, Duration::ZERO), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);

        let global = GlobalControl::new(&pos, Limits::depth(Depth::lower()), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);

        let global = GlobalControl::new(&pos, Limits::nodes(0), o);
        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);

        let global = GlobalControl::new(&pos, Limits::nodes(0), o);
        global.abort();

        let mut attention = Attention::default();
        let mut local = LocalControl::active(&global, &mut attention);
        assert_eq!(local.visit(pos.ply(), &pv), ControlFlow::Continue);
        assert_eq!(local.enter(d, &pv), ControlFlow::Continue);
    }

    #[proptest]
    fn visit_preserves_attention_pointer(limits: Limits, o: Duration) {
        let pos = Evaluator::default();
        let m = *pos.moves().iter().next().unwrap();
        let global = GlobalControl::new(&pos, limits, o);
        let mut attention = Attention::default();
        let mut ctrl = LocalControl::active(&global, &mut attention);
        let ptr = ctrl.attention(m).unwrap();
        ctrl.visit(pos.ply(), &Pv::empty(Score::drawn()));
        unsafe { ptr.as_ptr().write(Nodes::default()) }
    }
}
