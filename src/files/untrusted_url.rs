//! PHP's `Laravel\Ai\Files\UntrustedUrl`: fetching a remote file without reaching private or
//! internal addresses.
//!
//! Every hop is validated before it is requested: the scheme must be http or https, the host
//! must not be local, and every address it resolves to must be public. The connection is then
//! pinned to the addresses that were checked, so a second DNS answer can't swap in a private
//! one. Redirects are followed by hand, up to five, each validated the same way. The body may
//! not exceed `ai.remote_files.max_size` kilobytes (100 MB by default).

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::sync::{Arc, RwLock};

use laravel::http::client::{self, reqwest};
use laravel::stream::StreamExt;
use url::Url;

use crate::manager::AiManager;
use crate::Error;

const MAX_REDIRECTS: usize = 5;
pub(crate) const MAX_KILOBYTES: u64 = 100 * 1024;
const BLOCKED_HOSTS: &[&str] = &["localhost"];
const BLOCKED_HOST_SUFFIXES: &[&str] = &[".local", ".localhost"];

/// Resolves a hostname to its addresses.
pub type Resolver = Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>;

static RESOLVER: RwLock<Option<Resolver>> = RwLock::new(None);

/// A fetched remote file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteContent {
    pub body: Vec<u8>,
    pub content_type: Option<String>,
}

/// PHP's `UntrustedUrl::resolveUsing()`: resolve hostnames with the given callback, or the
/// system resolver when `None`.
///
/// Inside a running application the override applies to that application only, so parallel
/// tests don't see each other's resolvers. Outside one, such as while an application is being
/// configured, it sets the process-wide default that applications without an override use.
pub fn resolve_using(resolver: Option<Resolver>) {
    if laravel::context::Context::current().is_some() {
        AiManager::current().resolve_using(resolver);
    } else {
        *RESOLVER.write().unwrap_or_else(|e| e.into_inner()) = resolver;
    }
}

/// PHP's `UntrustedUrl::fetch()->throw()`.
pub async fn fetch(url: &str) -> Result<RemoteContent, Error> {
    let settings = AiManager::current().config().remote_files.clone();
    let kilobytes = settings.max_size;
    let limit = kilobytes * 1024;
    let mut url = url.to_string();

    for _ in 0..=MAX_REDIRECTS {
        let parsed = Url::parse(&url).map_err(|_| Error::invalid(format!("The remote file URL [{url}] must use http or https.")))?;
        let pins = validate(&parsed, &settings.allowed_hosts)?;
        let too_large = || Error::invalid(format!("The remote file URL [{parsed}] exceeds the maximum size of {kilobytes} kilobytes."));

        let host = parsed.host_str().unwrap_or_default().to_string();
        let response = client::get(url.clone())
            .configure_transport(move |transport| {
                let transport = transport.redirect(reqwest::redirect::Policy::none());
                if pins.is_empty() { transport } else { transport.resolve_to_addrs(&host, &pins) }
            })
            .stream()
            .await
            .map_err(Error::Request)?;

        if response.redirect()
            && let Some(location) = response.header("Location").filter(|l| !l.trim().is_empty())
        {
            url = parsed.join(location).map_err(|_| Error::invalid(format!("The remote file URL [{location}] is invalid.")))?.to_string();
            continue;
        }

        if response.header("Content-Length").and_then(|l| l.trim().parse::<u64>().ok()).is_some_and(|length| length > limit) {
            return Err(too_large());
        }
        let status = response.status();
        let content_type = response.header("Content-Type").map(str::to_string);
        let mut body = Vec::new();
        let mut chunks = response.chunks();
        while let Some(chunk) = chunks.next().await {
            let chunk = chunk.map_err(Error::Request)?;
            if body.len() as u64 + chunk.len() as u64 > limit {
                return Err(too_large());
            }
            body.extend_from_slice(&chunk);
        }
        if !status.is_success() {
            return Err(Error::Runtime(format!("HTTP request returned status code {}", status.as_u16())));
        }
        return Ok(RemoteContent { body, content_type });
    }

    Err(Error::invalid("The remote file URL redirected too many times."))
}

/// The `host:port:addresses` entries a fetch of the URL pins its connection to, after
/// validating it. Empty for an IP literal or an allowed host. PHP's `validate()`.
pub fn pins(url: &str, allowed_hosts: &[String]) -> Result<Vec<String>, Error> {
    let parsed = Url::parse(url).map_err(|_| Error::invalid(format!("The remote file URL [{url}] must use http or https.")))?;
    let addresses = validate(&parsed, allowed_hosts)?;
    if addresses.is_empty() {
        return Ok(Vec::new());
    }
    let joined: Vec<String> = addresses.iter().map(|a| a.ip().to_string()).collect();
    Ok(vec![format!("{}:{}:{}", parsed.host_str().unwrap_or_default(), addresses[0].port(), joined.join(","))])
}

fn validate(url: &Url, allowed_hosts: &[String]) -> Result<Vec<SocketAddr>, Error> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(Error::invalid(format!("The remote file URL [{url}] must use http or https.")));
    }
    let raw_host = url.host_str().unwrap_or_default();
    let host = raw_host.trim_start_matches('[').trim_end_matches(']').trim_end_matches('.').to_lowercase();
    if allowed_hosts.contains(&host) {
        return Ok(Vec::new());
    }
    if host.is_empty() || BLOCKED_HOSTS.contains(&host.as_str()) || BLOCKED_HOST_SUFFIXES.iter().any(|s| host.ends_with(s)) {
        return Err(Error::invalid(format!("The remote file URL [{url}] points to a blocked host.")));
    }

    let literal = host.parse::<IpAddr>().ok();
    let addresses: Vec<IpAddr> = match literal {
        Some(ip) => vec![ip],
        None => resolve(&host).iter().filter_map(|a| a.parse().ok()).collect(),
    };
    if addresses.is_empty() {
        return Err(Error::invalid(format!("The remote file URL [{url}] host could not be resolved.")));
    }
    if addresses.iter().any(|address| is_blocked(*address)) {
        return Err(Error::invalid(format!("The remote file URL [{url}] points to a blocked address.")));
    }
    if literal.is_some() {
        return Ok(Vec::new());
    }
    let port = url.port_or_known_default().unwrap_or(80);
    Ok(addresses.into_iter().map(|ip| SocketAddr::new(ip, port)).collect())
}

fn resolve(host: &str) -> Vec<String> {
    let resolver = match laravel::context::Context::current().and_then(|_| AiManager::current().resolver()) {
        Some(overridden) => overridden,
        None => RESOLVER.read().unwrap_or_else(|e| e.into_inner()).clone(),
    };
    if let Some(resolver) = resolver {
        return resolver(host);
    }
    (host, 0).to_socket_addrs().map(|addrs| addrs.map(|a| a.ip().to_string()).collect()).unwrap_or_default()
}

/// Whether the address is private, reserved, or otherwise internal.
pub fn is_blocked(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(v4) => !is_global_v4(v4),
        IpAddr::V6(v6) => {
            let segments = v6.segments();
            // The IPv4 address a NAT64 address carries is checked instead.
            if segments[..6] == [0x64, 0xff9b, 0, 0, 0, 0] {
                let octets = v6.octets();
                return !is_global_v4(Ipv4Addr::new(octets[12], octets[13], octets[14], octets[15]));
            }
            // Local-use NAT64, 64:ff9b:1::/48.
            if segments[..3] == [0x64, 0xff9b, 1] {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped() {
                return !is_global_v4(v4);
            }
            !is_global_v6(v6)
        }
    }
}

fn in_v4(ip: Ipv4Addr, network: [u8; 4], prefix: u32) -> bool {
    let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
    (u32::from(ip) & mask) == (u32::from(Ipv4Addr::from(network)) & mask)
}

/// PHP's `FILTER_FLAG_GLOBAL_RANGE` for IPv4.
fn is_global_v4(ip: Ipv4Addr) -> bool {
    const NON_GLOBAL: &[([u8; 4], u32)] = &[
        ([0, 0, 0, 0], 8),
        ([10, 0, 0, 0], 8),
        ([100, 64, 0, 0], 10),
        ([127, 0, 0, 0], 8),
        ([169, 254, 0, 0], 16),
        ([172, 16, 0, 0], 12),
        ([192, 0, 0, 0], 24),
        ([192, 0, 2, 0], 24),
        ([192, 168, 0, 0], 16),
        ([198, 18, 0, 0], 15),
        ([198, 51, 100, 0], 24),
        ([203, 0, 113, 0], 24),
        ([224, 0, 0, 0], 4),
        ([240, 0, 0, 0], 4),
    ];
    !NON_GLOBAL.iter().any(|(network, prefix)| in_v4(ip, *network, *prefix))
}

/// PHP's `FILTER_FLAG_GLOBAL_RANGE` for IPv6.
fn is_global_v6(ip: Ipv6Addr) -> bool {
    let s = ip.segments();
    let non_global = ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_multicast()
        || (s[0] & 0xfe00) == 0xfc00 // unique local fc00::/7
        || (s[0] & 0xffc0) == 0xfe80 // link local fe80::/10
        || (s[0] & 0xffc0) == 0xfec0 // site local fec0::/10
        || (s[0] == 0x2001 && s[1] == 0x0db8) // documentation 2001:db8::/32
        || (s[0] == 0x2001 && s[1] < 0x0200) // IETF protocol assignments 2001::/23
        || s[0] == 0x0100 && s[1..4] == [0, 0, 0] // discard-only 100::/64
        || s[..6] == [0, 0, 0, 0, 0, 0xffff] // mapped, checked as IPv4 above
        || s[..6] == [0, 0, 0, 0, 0, 0]; // IPv4-compatible
    !non_global
}
