//! A sandbox failure rendered for a log or an error response: the cause
//! chain, and the redacted tail of the output a failed command left behind.
//!
//! The driver's errors carry no command output, so the tail comes from the
//! driver's [`CommandFailure`] anywhere in the chain, which the adapter's own
//! commands fail with and an application can wrap its own in. The tail is
//! the failure's raw output, so it is sanitized here as command output is
//! everywhere else in the adapter.

use std::error::Error as StdError;
use std::fmt::Write as _;

use sandbox_driver::{CommandFailure, OutputSanitization};

use super::exec::redacted_output_tail;
use crate::environment::DEFAULT_EXEC_OUTPUT_TAIL_BYTES;
use crate::redact::Redactor;
use crate::types::ExecOutputTail;

/// The output tail of the first [`CommandFailure`] in `err`'s cause chain,
/// passed through `redactor` and capped to [`DEFAULT_EXEC_OUTPUT_TAIL_BYTES`]
/// per stream.
#[must_use]
pub fn default_redacted_output_tail(
    err: &(dyn StdError + 'static),
    redactor: &dyn Redactor,
) -> Option<ExecOutputTail> {
    let mut current = Some(err);
    while let Some(err) = current {
        if let Some(failure) = err.downcast_ref::<CommandFailure>() {
            let text = |bytes: &[u8]| {
                String::from_utf8_lossy(&OutputSanitization::StripAll.sanitize(bytes)).into_owned()
            };
            let mut tail = redacted_output_tail(
                &text(&failure.stdout_tail.bytes),
                &text(&failure.stderr_tail.bytes),
                DEFAULT_EXEC_OUTPUT_TAIL_BYTES,
                redactor,
            )?;
            // The failure kept only the newest bytes of each stream.
            tail.stdout_truncated |= failure.stdout_tail.omitted_bytes > 0;
            tail.stderr_truncated |= failure.stderr_tail.omitted_bytes > 0;
            return Some(tail);
        }
        current = err.source();
    }
    None
}

/// `err` with its causes, followed by the redacted output tail when a
/// [`CommandFailure`] in the chain carries one.
#[must_use]
pub fn display_for_log(err: &(dyn StdError + 'static), redactor: &dyn Redactor) -> String {
    let mut rendered = render_with_causes(err);
    if let Some(tail) = default_redacted_output_tail(err, redactor) {
        append_tail_for_log(
            &mut rendered,
            "stderr",
            tail.stderr.as_deref(),
            tail.stderr_truncated,
        );
        append_tail_for_log(
            &mut rendered,
            "stdout",
            tail.stdout.as_deref(),
            tail.stdout_truncated,
        );
    }
    rendered
}

/// `err`'s message, then each cause on its own `caused by:` line.
fn render_with_causes(err: &(dyn StdError + 'static)) -> String {
    let mut rendered = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        rendered.push_str("\n  caused by: ");
        rendered.push_str(&cause.to_string());
        source = cause.source();
    }
    rendered
}

fn append_tail_for_log(rendered: &mut String, stream: &str, tail: Option<&str>, truncated: bool) {
    let tail = tail.unwrap_or("");
    let _ = write!(
        rendered,
        "\n--- {stream} (truncated={truncated}, bytes={}) ---\n{tail}",
        tail.len()
    );
}

#[cfg(test)]
mod tests {
    use sandbox_driver::{
        Error as DriverError, ExecSpec, MutationOutcome, Termination, run_captured,
    };

    use super::*;
    use crate::redact::NoRedaction;
    use crate::sandbox_driver::test_support::{MockSandbox, exec_result};
    use crate::sandbox_driver::testing::MaskToken;

    const SECRET: &str = "ghs_xK9mZ2vL8nQ5rT1wY4bC7dF0gH3jE6pA";

    /// A push that failed with `stdout` and `stderr`, as the driver reports it.
    async fn failed_push(stdout: &str, stderr: &str) -> CommandFailure {
        let mock = MockSandbox {
            exec_result: exec_result(stdout, stderr, Some(128), Termination::Exited, 210),
            ..MockSandbox::default()
        };
        let captured = run_captured(&*mock.handle(), ExecSpec::bash("git push"))
            .await
            .unwrap();
        CommandFailure::new("metadata push", &captured)
    }

    #[derive(Debug, thiserror::Error)]
    #[error("{message}")]
    struct Wrapped {
        message: String,
        #[source]
        source:  CommandFailure,
    }

    #[tokio::test]
    async fn display_for_log_walks_the_chain_and_emits_the_tail() {
        let error = Wrapped {
            message: "metadata push failed".to_string(),
            source:  failed_push("last stdout line", "last stderr line").await,
        };

        let rendered = display_for_log(&error, &NoRedaction);

        assert!(rendered.contains("metadata push failed"));
        assert!(rendered.contains("caused by: "));
        assert!(
            rendered.contains("metadata push failed: the command exited with code 128"),
            "{rendered}"
        );
        assert!(rendered.contains("--- stderr (truncated=false, bytes=16) ---"));
        assert!(rendered.contains("last stderr line"));
        assert!(rendered.contains("--- stdout (truncated=false, bytes=16) ---"));
        assert!(rendered.contains("last stdout line"));
    }

    #[tokio::test]
    async fn display_for_log_redacts_through_the_applications_redactor() {
        let error = failed_push(
            &format!("stdout secret {SECRET}"),
            &format!("stderr secret {SECRET}"),
        )
        .await;

        let rendered = display_for_log(&error, &MaskToken(SECRET));

        assert!(
            !rendered.contains(SECRET),
            "log rendering leaked raw secret: {rendered}"
        );
        assert!(rendered.contains("REDACTED"));
    }

    #[test]
    fn display_for_log_for_a_plain_error_is_the_chain_alone() {
        let error = DriverError::Transport {
            message: "leaf failure".into(),
            outcome: MutationOutcome::Unknown,
        };

        let rendered = display_for_log(&error, &NoRedaction);

        assert!(rendered.contains("leaf failure"), "{rendered}");
        assert!(!rendered.contains("--- stderr"));
        assert!(!rendered.contains("--- stdout"));
        assert!(default_redacted_output_tail(&error, &NoRedaction).is_none());
    }
}
