//! One place where outgoing connections are configured.
//!
//! Tacet only ever connects to two kinds of place: the public download address of a model the
//! user asked for, and the language-model server the user configured (by default one running on
//! this machine). Nothing about the user or their meetings is put into a request header.

use std::time::Duration;

use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
use ureq::Agent;

/// What we call ourselves to servers. Deliberately generic.
const USER_AGENT: &str = concat!("tacet/", env!("CARGO_PKG_VERSION"));

/// Timeouts for a connection.
#[derive(Clone, Copy, Debug)]
pub struct Timeouts {
    /// Longest wait for the connection to open.
    pub connect: Duration,
    /// Longest silence tolerated while data is flowing.
    pub idle: Duration,
    /// Longest time for the whole exchange, if any.
    pub total: Option<Duration>,
}

impl Timeouts {
    /// For large downloads: no overall limit, but a stalled connection is given up on.
    pub const DOWNLOAD: Timeouts =
        Timeouts { connect: Duration::from_secs(20), idle: Duration::from_secs(45), total: None };

    /// For a quick question to a local service ("are you there?").
    pub const PROBE: Timeouts = Timeouts {
        connect: Duration::from_millis(1500),
        idle: Duration::from_secs(4),
        total: Some(Duration::from_secs(5)),
    };

    /// For a language model that may take minutes to load and answer.
    pub const GENERATE: Timeouts =
        Timeouts { connect: Duration::from_secs(5), idle: Duration::from_secs(600), total: None };
}

/// Build a client. Statuses such as 404 are returned as responses, not as errors, so callers can
/// report what the server said.
pub fn agent(timeouts: Timeouts) -> Agent {
    let tls = TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build();
    let config = Agent::config_builder()
        .tls_config(tls)
        .user_agent(USER_AGENT)
        .http_status_as_error(false)
        .timeout_connect(Some(timeouts.connect))
        .timeout_per_read(Some(timeouts.idle))
        .timeout_global(timeouts.total)
        .build();
    Agent::new_with_config(config)
}
