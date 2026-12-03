//! Ported from tests/Unit/Responses/Data/ScoreAnswerTest.php.

use std::collections::BTreeMap;

use laravel_ai_rs::classification::ScoreAnswer;
use serde_json::{Value, json};

fn legend() -> BTreeMap<i64, Value> {
    BTreeMap::from([(0, json!("Low")), (1, json!("Medium")), (2, json!("High"))])
}

#[test]
fn score_answer_reports_the_most_probable_level() {
    let answer = ScoreAnswer { score: 1.99, probabilities: BTreeMap::from([(0, 0.0), (1, 0.01), (2, 0.99)]), legend: legend(), confidence: None };

    assert_eq!(answer.level(), 2);
    assert_eq!(answer.label(), Some(&json!("High")));
    assert_eq!(answer.normalized(), 0.995);
}

#[test]
fn score_answer_rounds_the_score_when_no_distribution_was_reported() {
    let answer = ScoreAnswer { score: 0.4, probabilities: BTreeMap::new(), legend: legend(), confidence: None };

    assert_eq!(answer.level(), 0);
    assert_eq!(answer.label(), Some(&json!("Low")));
}
