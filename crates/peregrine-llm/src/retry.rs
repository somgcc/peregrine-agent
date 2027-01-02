//! Sending a request, and deciding whether a failure is worth another try.
//!
//! Only failures before the first streamed byte are retried: after that the
//! user has already seen part of the answer.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::{Client, RequestBuilder, Response, StatusCode};

/// Tries after the first one.
const MAX_RETRIES: u32 = 5;
/// Longest single wait. A provider that asks for more has effectively said
/// no, and the user should hear that now.
const MAX_DELAY: Duration = Duration::from_secs(60);

pub(crate) enum Failure {
    Retry { delay: Duration, reason: String },
    Fatal(String),
}

pub(crate) fn http_client() -> Client {
    Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .build()
        .unwrap_or_default()
}

/// Send once. `attempt` counts the retries already made.
pub(crate) async fn send(request: RequestBuilder, attempt: u32) -> Result<Response, Failure> {
    let (reason, asked, retryable) = match request.send().await {
        Ok(resp) if resp.status().is_success() => return Ok(resp),
        Ok(resp) => {
            let status = resp.status();
            let asked = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok()?.trim().parse::<f64>().ok())
                .and_then(|s| Duration::try_from_secs_f64(s).ok());
            let text = resp.text().await.unwrap_or_default();
            (
                format!("provider returned {status}: {text}"),
                asked,
                is_transient(status),
            )
        }
        Err(e) => {
            let transient = e.is_connect() || e.is_timeout() || e.is_request();
            (format!("request failed: {e}"), None, transient)
        }
    };
    let delay = asked.unwrap_or_else(|| backoff(attempt, jitter()));
    if retryable && attempt < MAX_RETRIES && delay <= MAX_DELAY {
        Err(Failure::Retry { delay, reason })
    } else {
        Err(Failure::Fatal(reason))
    }
}

fn is_transient(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 409 | 429 | 500 | 502 | 503 | 504 | 529)
}

/// 0.5 s, 1 s, 2 s, ... plus up to a quarter, so parallel agents that were
/// refused together do not come back together.
fn backoff(attempt: u32, jitter: f64) -> Duration {
    Duration::from_millis(500 << attempt.min(6)).mul_f64(1.0 + jitter / 4.0)
}

/// 0.0..1.0 from the clock; good enough to spread retries.
fn jitter() -> f64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    f64::from(nanos % 1000) / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_and_jitter_only_adds() {
        assert_eq!(backoff(0, 0.0), Duration::from_millis(500));
        assert_eq!(backoff(3, 0.0), Duration::from_secs(4));
        assert_eq!(backoff(0, 1.0), Duration::from_millis(625));
    }
}
