//! A connection opened by a synchronous provider check is pooled by the HTTP client and reused by
//! later turns.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use combosight_agent::agent::{AgentLimits, SessionConfig, TurnRequest, TurnStatus};
use combosight_agent::cancellation::Cancellation;
use combosight_agent::model::GenerationSettings;
use combosight_agent::providers::{OllamaConfig, OllamaProvider};
use combosight_agent::runtime::{Runtime, RuntimeConfig};

const SSE: &str = concat!(
    "event: response.output_text.delta\n",
    "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
    "event: response.completed\n",
    "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n"
);

fn read_request_line(stream: &mut TcpStream) -> Option<String> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte).ok()? == 0 {
            return None;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    let length = head
        .lines()
        .find_map(|line| {
            line.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .and_then(|value| value.trim().parse::<usize>().ok())
        })
        .unwrap_or(0);
    stream.read_exact(&mut vec![0u8; length]).ok()?;
    head.lines().next().map(str::to_owned)
}

/// Serves every request on one keep-alive connection.
fn serve_keep_alive() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        while let Some(line) = read_request_line(&mut stream) {
            let _ = if line.starts_with("GET") {
                let body = r#"{"data":[{"id":"m"}]}"#;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
            } else {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{SSE}\r\n0\r\n\r\n",
                    SSE.len()
                )
            };
        }
    });
    port
}

#[test]
fn turn_streams_over_the_connection_a_provider_check_opened() {
    let config = OllamaConfig {
        base_url: format!("http://127.0.0.1:{}/v1", serve_keep_alive()),
        ..OllamaConfig::default()
    };
    let runtime = Runtime::new(RuntimeConfig::default()).unwrap();
    let session = runtime
        .create_session(SessionConfig {
            provider: Arc::new(OllamaProvider::new(config).unwrap()),
            model: "m".into(),
            host_instructions: String::new(),
            session_instructions: String::new(),
            generation_settings: GenerationSettings::default(),
            limits: AgentLimits::default(),
        })
        .unwrap();
    runtime.check_provider(&session).unwrap();
    let turn = runtime
        .start_turn(TurnRequest {
            session_id: session,
            text: "hello".into(),
            cancellation: Cancellation::new(),
        })
        .unwrap();
    let outcome = turn
        .outcome_timeout(Duration::from_secs(5))
        .unwrap()
        .expect("the turn must not hang on a pooled connection");
    assert_eq!(outcome.status, TurnStatus::Succeeded);
    assert_eq!(outcome.text, "hi");
    runtime.shutdown().unwrap();
}
