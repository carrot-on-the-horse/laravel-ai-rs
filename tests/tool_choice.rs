//! Ported from tests/Unit/ToolChoiceTest.php

mod common;

use std::sync::Arc;

use common::agents::{AssistantAgent, AttributeToolChoiceAgent, ToolChoiceAgent};
use laravel_ai_rs::gateway::TextGenerationOptions;
use laravel_ai_rs::{Agent, ToolChoice};
use serde_json::json;

fn options_for(agent: impl Agent) -> TextGenerationOptions {
    TextGenerationOptions::for_agent(Arc::new(agent))
}

#[test]
fn constructor_and_tool_build_the_expected_mode_and_tool_name() {
    let auto = ToolChoice::new(ToolChoice::AUTO, None).unwrap();
    assert_eq!(auto.mode, ToolChoice::AUTO);
    assert_eq!(auto.tool_name, None);
    assert_eq!(ToolChoice::new(ToolChoice::NONE, None).unwrap().mode, ToolChoice::NONE);
    assert_eq!(ToolChoice::new(ToolChoice::REQUIRED, None).unwrap().mode, ToolChoice::REQUIRED);
    assert_eq!(ToolChoice::tool("calculator").mode, ToolChoice::TOOL);
    assert_eq!(ToolChoice::tool("calculator").tool_name.as_deref(), Some("calculator"));
}

#[test]
fn tool_mode_requires_a_non_empty_tool_name() {
    assert!(ToolChoice::new(ToolChoice::TOOL, None).is_err());
    assert!(ToolChoice::new(ToolChoice::TOOL, Some("")).is_err());
}

#[test]
fn non_tool_modes_reject_a_tool_name() {
    assert!(ToolChoice::new(ToolChoice::AUTO, Some("x")).is_err());
    assert!(ToolChoice::new(ToolChoice::REQUIRED, Some("x")).is_err());
}

#[test]
fn from_coerces_instances_and_strings() {
    assert_eq!(ToolChoice::from_value(&json!("auto")).unwrap().mode, ToolChoice::AUTO);
    assert_eq!(ToolChoice::from_value(&json!("required")).unwrap().mode, ToolChoice::REQUIRED);
    assert_eq!("required".parse::<ToolChoice>().unwrap(), ToolChoice::required());
}

#[test]
fn from_accepts_array_shorthand_for_tool_selection() {
    for key in ["tool", "toolName", "name"] {
        let choice = ToolChoice::from_value(&json!({ key: "calculator" })).unwrap();
        assert_eq!(choice.tool_name.as_deref(), Some("calculator"));
    }
}

#[test]
fn from_rejects_invalid_values() {
    assert!(ToolChoice::from_value(&json!("bogus")).is_err());
    assert!(ToolChoice::from_value(&json!({"unexpected": "value"})).is_err());
}

#[test]
fn options_resolve_tool_choice_from_the_attribute() {
    let options = options_for(AttributeToolChoiceAgent);

    assert_eq!(options.tool_choice.unwrap().mode, ToolChoice::REQUIRED);
}

#[test]
fn options_resolve_tool_choice_from_the_method_over_the_attribute() {
    let options = options_for(ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")));
    let choice = options.tool_choice.unwrap();

    assert_eq!(choice.mode, ToolChoice::TOOL);
    assert_eq!(choice.tool_name.as_deref(), Some("custom_named_tool"));
}

#[test]
fn options_coerce_a_plain_string_from_the_method() {
    let options = options_for(ToolChoiceAgent::new("required".parse().unwrap()));

    assert_eq!(options.tool_choice.unwrap().mode, ToolChoice::REQUIRED);
}

#[test]
fn options_leave_tool_choice_null_when_the_agent_declares_none() {
    assert!(options_for(AssistantAgent).tool_choice.is_none());
    assert!(options_for(ToolChoiceAgent::default()).tool_choice.is_none());
}

#[test]
fn forstep_releases_a_forced_tool_choice_after_the_first_step() {
    for choice in [ToolChoice::required(), ToolChoice::tool("calculator")] {
        let mode = choice.mode.clone();
        let options = TextGenerationOptions { tool_choice: Some(choice), ..Default::default() };

        assert_eq!(options.for_step(0), options);
        assert_eq!(options.for_step(0).tool_choice.unwrap().mode, mode);
        assert!(options.for_step(1).tool_choice.is_none());
        assert!(options.for_step(2).tool_choice.is_none());
    }
}

#[test]
fn forstep_keeps_auto_and_none_tool_choices_on_every_step() {
    for choice in [ToolChoice::auto(), ToolChoice::none()] {
        let mode = choice.mode.clone();
        let options = TextGenerationOptions { tool_choice: Some(choice), ..Default::default() };

        assert_eq!(options.for_step(0).tool_choice.unwrap().mode, mode);
        assert_eq!(options.for_step(3).tool_choice.unwrap().mode, mode);
    }
}

#[test]
fn forstep_preserves_other_options_when_releasing_the_tool_choice() {
    let options = TextGenerationOptions {
        max_steps: Some(4),
        max_tokens: Some(256),
        temperature: Some(0.7),
        top_p: Some(0.9),
        tool_choice: Some(ToolChoice::required()),
        ..Default::default()
    };

    let stepped = options.for_step(1);

    assert!(stepped.tool_choice.is_none());
    assert_eq!(stepped.max_steps, Some(4));
    assert_eq!(stepped.max_tokens, Some(256));
    assert_eq!(stepped.temperature, Some(0.7));
    assert_eq!(stepped.top_p, Some(0.9));
}

#[test]
fn forstep_is_a_no_op_when_no_tool_choice_is_set() {
    let options = TextGenerationOptions { max_steps: Some(3), ..Default::default() };

    assert_eq!(options.for_step(2), options);
}
