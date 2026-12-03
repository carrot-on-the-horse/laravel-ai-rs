//! Decoding the `application/vnd.amazon.eventstream` body of `ConverseStream`.
//!
//! Each message is a prelude (total length, headers length, prelude CRC32), the headers, the
//! payload, and a CRC32 of the whole message. An `event` message becomes `{eventType: payload}`,
//! the shape the AWS SDK yields; an `exception` message becomes an error.

use serde_json::{Map, Value};

use crate::Error;

/// CRC-32 (IEEE), as the event stream uses.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn be32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// A decoded message: its string headers and payload.
struct Message {
    headers: Map<String, Value>,
    payload: Vec<u8>,
}

/// Buffers body chunks and yields whole messages.
#[derive(Default)]
pub(super) struct Decoder {
    buffer: Vec<u8>,
}

impl Decoder {
    /// Add a chunk and decode every message it completes, as SDK-shaped events.
    pub(super) fn push(&mut self, chunk: &[u8], provider: &str) -> Result<Vec<Value>, Error> {
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();
        while let Some(message) = self.next_message()? {
            events.push(to_event(message, provider)?);
        }
        Ok(events)
    }

    fn next_message(&mut self) -> Result<Option<Message>, Error> {
        if self.buffer.len() < 12 {
            return Ok(None);
        }
        let total = be32(&self.buffer[0..4]) as usize;
        let headers_length = be32(&self.buffer[4..8]) as usize;
        if total < 16 + headers_length {
            return Err(malformed("message length"));
        }
        if crc32(&self.buffer[0..8]) != be32(&self.buffer[8..12]) {
            return Err(malformed("prelude checksum"));
        }
        if self.buffer.len() < total {
            return Ok(None);
        }

        let message: Vec<u8> = self.buffer.drain(..total).collect();
        if crc32(&message[..total - 4]) != be32(&message[total - 4..]) {
            return Err(malformed("message checksum"));
        }

        let headers = decode_headers(&message[12..12 + headers_length])?;
        Ok(Some(Message { headers, payload: message[12 + headers_length..total - 4].to_vec() }))
    }
}

fn malformed(what: &str) -> Error {
    Error::Runtime(format!("Malformed Bedrock event stream: invalid {what}."))
}

fn decode_headers(mut bytes: &[u8]) -> Result<Map<String, Value>, Error> {
    let mut headers = Map::new();
    while !bytes.is_empty() {
        let name_length = usize::from(bytes[0]);
        let name = String::from_utf8_lossy(bytes.get(1..1 + name_length).ok_or_else(|| malformed("header"))?).into_owned();
        bytes = &bytes[1 + name_length..];
        let kind = *bytes.first().ok_or_else(|| malformed("header"))?;
        bytes = &bytes[1..];
        let (value, length) = match kind {
            0 => (Value::Bool(true), 0),
            1 => (Value::Bool(false), 0),
            2 => (Value::from(*bytes.first().ok_or_else(|| malformed("header"))? as i8), 1),
            3 => (Value::from(i16::from_be_bytes(bytes.get(..2).ok_or_else(|| malformed("header"))?.try_into().unwrap())), 2),
            4 => (Value::from(i32::from_be_bytes(bytes.get(..4).ok_or_else(|| malformed("header"))?.try_into().unwrap())), 4),
            5 | 8 => (Value::from(i64::from_be_bytes(bytes.get(..8).ok_or_else(|| malformed("header"))?.try_into().unwrap())), 8),
            6 | 7 => {
                let length = usize::from(u16::from_be_bytes(bytes.get(..2).ok_or_else(|| malformed("header"))?.try_into().unwrap()));
                let value = bytes.get(2..2 + length).ok_or_else(|| malformed("header"))?;
                (Value::String(String::from_utf8_lossy(value).into_owned()), 2 + length)
            }
            9 => (Value::Null, 16),
            _ => return Err(malformed("header type")),
        };
        bytes = bytes.get(length..).ok_or_else(|| malformed("header"))?;
        headers.insert(name, value);
    }
    Ok(headers)
}

fn to_event(message: Message, provider: &str) -> Result<Value, Error> {
    let header = |name: &str| message.headers.get(name).and_then(Value::as_str).unwrap_or_default().to_string();
    let payload: Value = serde_json::from_slice(&message.payload).unwrap_or_default();

    match header(":message-type").as_str() {
        "exception" => {
            let kind = header(":exception-type");
            // Stream exceptions are named in lower camel case (`throttlingException`).
            let mut code = kind.clone();
            if let Some(first) = code.get_mut(..1) {
                first.make_ascii_uppercase();
            }
            let message = payload.get("message").or_else(|| payload.get("Message")).and_then(Value::as_str).unwrap_or(&kind);
            Err(super::exception::from_aws(provider, &code, message))
        }
        "error" => Err(super::exception::from_aws(provider, &header(":error-code"), &header(":error-message"))),
        _ => {
            let mut event = Map::new();
            event.insert(header(":event-type"), payload);
            Ok(Value::Object(event))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
