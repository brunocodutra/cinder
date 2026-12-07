use crate::nnue::{Decision, Value};
use crate::{chess::Move, search::*, util::Num};
use std::fmt::{self, Display, Formatter};
use std::{ops::Mul, time::Duration};

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(test, derive(test_strategy::Arbitrary))]
#[allow(clippy::large_enum_variant)]
pub enum Outbound {
    BestMove(Option<Move>),
    ReadyOk,
    Info {
        depth: Depth,
        seldepth: u16,
        time: Duration,
        nodes: u64,
        tbhits: u64,
        hashfull: u16,
        pv: Option<Pv>,
    },
    UciOk,
}

impl From<Option<Move>> for Outbound {
    fn from(m: Option<Move>) -> Self {
        Outbound::BestMove(m)
    }
}

impl From<Info> for Outbound {
    fn from(info: Info) -> Self {
        Outbound::Info {
            depth: info.depth,
            seldepth: info.seldepth,
            time: info.time,
            nodes: info.nodes,
            tbhits: info.tbhits,
            hashfull: info.hashfull.mul(1000.0).saturate(),
            pv: Some(info.pv),
        }
    }
}

impl From<Stats> for Outbound {
    fn from(summary: Stats) -> Self {
        Outbound::Info {
            depth: summary.depth,
            seldepth: summary.seldepth,
            time: summary.time,
            nodes: summary.nodes,
            tbhits: summary.tbhits,
            hashfull: summary.hashfull.mul(1000.0).saturate(),
            pv: None,
        }
    }
}

impl Display for Outbound {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Outbound::BestMove(None) => f.write_str("bestmove 0000"),
            Outbound::BestMove(Some(best)) => write!(f, "bestmove {best}"),
            Outbound::ReadyOk => f.write_str("readyok"),
            Outbound::Info {
                depth,
                seldepth,
                time,
                nodes,
                tbhits,
                hashfull,
                pv,
            } => {
                let ms = time.as_millis();
                let nps = *nodes as u128 * 1000 / ms.max(1);
                write!(f, "info depth {depth} seldepth {seldepth}")?;
                write!(f, " time {ms} nodes {nodes} nps {nps}")?;
                write!(f, " tbhits {tbhits} hashfull {hashfull}")?;

                if let Some(pv) = pv {
                    const NORMALIZE_TO_PAWN_VALUE: i32 = 78;
                    let cp = pv.saturate::<Value>().cast::<i32>() * 100 / NORMALIZE_TO_PAWN_VALUE;

                    match pv.decision() {
                        Decision::Mating(p) => write!(f, " score mate {}", (p + 1) / 2)?,
                        Decision::Mated(p) => write!(f, " score mate -{}", (p + 1) / 2)?,
                        Decision::None | Decision::Winning(_) | Decision::Losing(_) => {
                            write!(f, " score cp {cp}")?;
                        }
                    }

                    if pv.head().is_some() {
                        write!(f, " pv {}", pv.moves())?;
                    }
                }

                Ok(())
            }

            Outbound::UciOk => {
                writeln!(f, "id name Cinder {}", env!("CARGO_PKG_VERSION"))?;
                writeln!(f, "id author Bruno Dutra")?;

                writeln!(
                    f,
                    "option name {} type spin default {} min {} max {}",
                    HashSize::NAME,
                    HashSize::default(),
                    HashSize::lower(),
                    HashSize::upper()
                )?;

                writeln!(
                    f,
                    "option name {} type spin default {} min {} max {}",
                    ThreadCount::NAME,
                    ThreadCount::default(),
                    ThreadCount::lower(),
                    ThreadCount::upper()
                )?;

                writeln!(
                    f,
                    "option name {} type spin default {} min {} max {}",
                    MoveOverhead::NAME,
                    MoveOverhead::default(),
                    MoveOverhead::lower(),
                    MoveOverhead::upper()
                )?;

                writeln!(
                    f,
                    "option name {} type string default <empty>",
                    SyzygyPath::NAME
                )?;

                f.write_str("uciok")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::parsers::*;
    use nom::error::Error as ParseError;
    use nom::{branch::*, bytes::complete::*, combinator::*, multi::*, *};
    use test_strategy::proptest;

    fn uciok(input: &str) -> IResult<&str, &str, ParseError<&str>> {
        recognize((find(t(tag("uciok"))), eof)).parse(input)
    }

    fn readyok(input: &str) -> IResult<&str, &str, ParseError<&str>> {
        recognize((t(tag("readyok")), eof)).parse(input)
    }

    fn info(input: &str) -> IResult<&str, &str, ParseError<&str>> {
        let score = field("score", (t(alt([tag("cp"), tag("mate")])), int::<i64>));
        let pv = field("pv", separated_list1(tag(" "), word));
        let info = (
            tag("info"),
            field("depth", int::<u64>),
            field("seldepth", int::<u64>),
            field("time", millis),
            field("nodes", int::<u64>),
            field("nps", int::<u64>),
            field("tbhits", int::<u64>),
            field("hashfull", int::<u64>),
            opt((score, opt(pv))),
        );

        recognize((info, eof)).parse(input)
    }

    fn bestmove(input: &str) -> IResult<&str, &str, ParseError<&str>> {
        recognize((field("bestmove", t(alt((tag("0000"), word)))), eof)).parse(input)
    }

    #[proptest]
    #[cfg_attr(miri, ignore)]
    fn displays_valid_uci_commands(o: Outbound) {
        let mut parser = match o {
            Outbound::UciOk => uciok,
            Outbound::ReadyOk => readyok,
            Outbound::Info { .. } => info,
            Outbound::BestMove(..) => bestmove,
        };

        parser.parse(&o.to_string()).expect("is ok");
    }
}
