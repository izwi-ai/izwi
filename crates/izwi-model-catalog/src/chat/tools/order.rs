//! Tool results in the order of the calls they answer, for templates that
//! read them that way (Qwen4). The ids that tie a result to its call never
//! reach a family, so the server orders the messages before it hands them
//! over.

use crate::catalog::{ModelFamily, ModelVariant};

/// Whether `variant`'s template reads tool results in the order of the
/// calls they answer, so the server sorts each run of results with
/// [`tool_result_order`] before rendering (Qwen4).
pub fn orders_tool_results_by_call(variant: ModelVariant) -> bool {
    variant.family() == ModelFamily::Qwen4Chat
}

/// What a message is to [`tool_result_order`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolOrderItem<'a> {
    /// An assistant turn: the id of each of its calls, in order (`None`
    /// for a call without one).
    Calls(Vec<Option<&'a str>>),
    /// A tool result, with the id of the call it answers.
    Result(Option<&'a str>),
    /// Any other message.
    Other,
}

/// The message order with each run of consecutive tool results sorted into
/// the order of the latest assistant turn's calls, as Qwen4's template
/// does: a call's position counts every call before it (id or not), the
/// first of two calls with one id is the one matched, and results that
/// answer the same call keep their order. A run with a result that matches
/// no call keeps its order. Returns indices into `items`.
pub fn tool_result_order(items: &[ToolOrderItem<'_>]) -> Vec<usize> {
    let mut order = Vec::with_capacity(items.len());
    let mut calls: &[Option<&str>] = &[];
    let mut index = 0;
    while index < items.len() {
        match &items[index] {
            ToolOrderItem::Calls(ids) => {
                calls = ids;
                order.push(index);
                index += 1;
            }
            ToolOrderItem::Other => {
                order.push(index);
                index += 1;
            }
            ToolOrderItem::Result(_) => {
                let start = index;
                let mut positions = Vec::new();
                while let Some(ToolOrderItem::Result(id)) = items.get(index) {
                    positions
                        .push(id.and_then(|id| calls.iter().position(|call| *call == Some(id))));
                    index += 1;
                }
                let mut run = (start..index).collect::<Vec<_>>();
                if positions.iter().all(Option::is_some) {
                    // A stable sort keeps the order of results for one call.
                    run.sort_by_key(|item| positions[item - start]);
                }
                order.extend(run);
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::ToolOrderItem::{Calls, Other, Result};
    use super::*;

    #[test]
    fn only_qwen4_sorts_its_results() {
        assert!(orders_tool_results_by_call(ModelVariant::Qwen4Moe35BA3BFp8));
        assert!(!orders_tool_results_by_call(
            ModelVariant::Qwen36Moe35BA3BFp8
        ));
    }

    #[test]
    fn results_follow_their_calls() {
        let items = [
            Other,
            Calls(vec![Some("a"), None, Some("b"), Some("a")]),
            Result(Some("b")),
            Result(Some("a")),
            Result(Some("b")),
            Other,
        ];
        assert_eq!(tool_result_order(&items), [0, 1, 3, 2, 4, 5]);
    }

    #[test]
    fn a_run_with_an_unknown_result_keeps_its_order() {
        let items = [
            Calls(vec![Some("a"), Some("b")]),
            Result(Some("b")),
            Result(Some("z")),
            Result(Some("a")),
            Other,
            // Each run is sorted on its own, against the latest calls.
            Result(Some("b")),
            Result(Some("a")),
        ];
        assert_eq!(tool_result_order(&items), [0, 1, 2, 3, 4, 6, 5]);
        let items = [Calls(vec![Some("a")]), Result(None), Result(Some("a"))];
        assert_eq!(tool_result_order(&items), [0, 1, 2]);
        // Results before any assistant turn match nothing.
        assert_eq!(tool_result_order(&[Result(Some("a"))]), [0]);
    }
}
