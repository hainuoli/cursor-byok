//! Idle keep-alive and clean stream termination for Cursor `RunInferenceSSE`.
//!
//! Cursor's local-loop client aborts a `RunInference` attempt when no server
//! frame arrives for 90s ("RunInference attempt stalled: no frames for 90000ms")
//! and then resumes until it gives up. Both the local BYOK route and the
//! upstream passthrough route can sit idle that long while a provider is
//! thinking, so each route injects `RunInferenceServerMessage.heartbeat` frames
//! whenever the stream has been quiet for `RUN_INFERENCE_HEARTBEAT_IDLE`.
use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use axum::body::Bytes;
use futures_util::{Future, Stream, StreamExt};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::cursor::{
    inference::upstream_sse::UpstreamRewrite,
    protocol::{connect, proto::inference as pb},
};

pub(crate) const RUN_INFERENCE_SSE_PATH: &str = "/aiserver.v1.InferenceService/RunInferenceSSE";

/// Idle window before a heartbeat frame is injected. Cursor's stall detector
/// fires at 90s, so this stays an order of magnitude below it.
pub(crate) const RUN_INFERENCE_HEARTBEAT_IDLE: Duration = Duration::from_secs(15);

const UPSTREAM_PREMATURE_END: &str =
    "upstream RunInference stream closed without an end-of-stream frame";

/// Encodes one `RunInferenceServerMessage.heartbeat` frame in the same Connect
/// envelope the rest of this stream uses.
pub(crate) fn heartbeat_frame() -> Option<Bytes> {
    let message = pb::RunInferenceServerMessage {
        message: Some(pb::run_inference_server_message::Message::Heartbeat(
            pb::RunInferenceHeartbeat::default(),
        )),
    };
    connect::encode_message(&message).ok()
}

/// Encodes the Connect `END_STREAM` frame used to close a stream that the
/// upstream abandoned, so the client never sees a bare disconnect.
pub(crate) fn error_end_stream_frame(message: &str) -> Option<Bytes> {
    connect::encode_error_end_stream(&connect::ConnectStreamError {
        code: connect::ConnectCode::Unavailable,
        message: message.to_owned(),
        details: Vec::new(),
    })
    .ok()
}

/// Tracks how long the client has been waiting without a real frame.
pub(crate) struct IdleHeartbeat {
    interval: Duration,
    last_frame: tokio::time::Instant,
}

impl IdleHeartbeat {
    pub(crate) fn new(interval: Duration) -> Self {
        Self {
            interval,
            last_frame: tokio::time::Instant::now(),
        }
    }

    fn deadline(&self) -> tokio::time::Instant {
        self.last_frame + self.interval
    }

    fn touch(&mut self) {
        self.last_frame = tokio::time::Instant::now();
    }
}

pub(crate) enum KeepaliveItem<T> {
    Item(T),
    Heartbeat(Bytes),
}

/// Wraps a source stream and interleaves heartbeat frames while it is idle.
///
/// Real frames always win over the timer so a busy stream never delays data,
/// and every frame is emitted whole: a heartbeat is a standalone Connect
/// envelope, never spliced into a partially received frame.
pub(crate) struct IdleHeartbeatStream<S> {
    source: S,
    keepalive: IdleHeartbeat,
    sleep: Pin<Box<tokio::time::Sleep>>,
    heartbeat: Option<Bytes>,
    source_done: bool,
}

impl<S> IdleHeartbeatStream<S> {
    pub(crate) fn new(source: S, interval: Duration) -> Self {
        let keepalive = IdleHeartbeat::new(interval);
        let sleep = Box::pin(tokio::time::sleep_until(keepalive.deadline()));
        Self {
            source,
            keepalive,
            sleep,
            heartbeat: heartbeat_frame(),
            source_done: false,
        }
    }
}

impl<S, T> Stream for IdleHeartbeatStream<S>
where
    S: Stream<Item = T> + Unpin,
{
    type Item = KeepaliveItem<T>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.source_done {
            return Poll::Ready(None);
        }
        match Pin::new(&mut this.source).poll_next(cx) {
            Poll::Ready(Some(item)) => {
                this.keepalive.touch();
                this.sleep.as_mut().reset(this.keepalive.deadline());
                return Poll::Ready(Some(KeepaliveItem::Item(item)));
            }
            Poll::Ready(None) => {
                this.source_done = true;
                return Poll::Ready(None);
            }
            Poll::Pending => {}
        }
        match this.sleep.as_mut().poll(cx) {
            Poll::Ready(()) => {
                this.keepalive.touch();
                this.sleep.as_mut().reset(this.keepalive.deadline());
                match this.heartbeat.clone() {
                    Some(frame) => Poll::Ready(Some(KeepaliveItem::Heartbeat(frame))),
                    None => Poll::Pending,
                }
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Local BYOK route: forwards replayable run output with idle heartbeats.
pub(crate) fn local_inference_stream(
    receiver: mpsc::UnboundedReceiver<Bytes>,
    interval: Duration,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let mut source = Box::pin(IdleHeartbeatStream::new(
        UnboundedReceiverStream::new(receiver),
        interval,
    ));
    async_stream::stream! {
        while let Some(item) = source.next().await {
            match item {
                KeepaliveItem::Heartbeat(frame) => yield Ok::<Bytes, Infallible>(frame),
                KeepaliveItem::Item(frame) => {
                    let complete = frame
                        .first()
                        .is_some_and(|flag| flag & connect::END_STREAM_FLAG != 0);
                    yield Ok::<Bytes, Infallible>(frame);
                    if complete {
                        return;
                    }
                }
            }
        }
    }
}

/// Upstream route: rewrites upstream frames and closes the stream with a
/// Connect `END_STREAM` whenever upstream ends without one.
pub(crate) fn upstream_inference_stream<S>(
    upstream: S,
    mut rewrite: UpstreamRewrite,
    interval: Duration,
) -> impl Stream<Item = Result<Bytes, Infallible>>
where
    S: Stream<Item = Result<Bytes, axum::Error>> + Unpin,
{
    let mut source = Box::pin(IdleHeartbeatStream::new(upstream, interval));
    async_stream::stream! {
        let mut saw_end_stream = false;
        // A fail-open raw passthrough can leave the client mid-frame, so no
        // heartbeat or synthetic END_STREAM may follow until framing resyncs.
        let mut frame_sync_lost = false;
        while let Some(item) = source.next().await {
            match item {
                KeepaliveItem::Heartbeat(frame) => {
                    if !saw_end_stream && !frame_sync_lost {
                        yield Ok::<Bytes, Infallible>(frame);
                    }
                }
                KeepaliveItem::Item(Err(error)) => {
                    tracing::warn!(?error, "upstream RunInference stream ended with error");
                    if !saw_end_stream && !frame_sync_lost {
                        if let Some(frame) = error_end_stream_frame(&error.to_string()) {
                            yield Ok::<Bytes, Infallible>(frame);
                        }
                    }
                    return;
                }
                KeepaliveItem::Item(Ok(bytes)) => match rewrite.ingest(bytes.clone()) {
                    Ok(frames) => {
                        for frame in frames {
                            if frame
                                .first()
                                .is_some_and(|flag| flag & connect::END_STREAM_FLAG != 0)
                            {
                                saw_end_stream = true;
                            }
                            yield Ok::<Bytes, Infallible>(frame);
                        }
                    }
                    Err(error) => {
                        tracing::warn!(%error, "upstream RunInference rewrite failed");
                        frame_sync_lost = true;
                        yield Ok::<Bytes, Infallible>(bytes);
                    }
                },
            }
        }
        if !saw_end_stream && !frame_sync_lost {
            if let Some(frame) = error_end_stream_frame(UPSTREAM_PREMATURE_END) {
                yield Ok::<Bytes, Infallible>(frame);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cursor::{
        protocol::proto::inference as pb, services::official_catalog::OfficialCatalog,
    };
    use prost::Message;
    use std::io;
    use tokio::sync::mpsc as tokio_mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    const IDLE: Duration = Duration::from_millis(100);

    fn text_frame(text: &str) -> Bytes {
        let message = pb::RunInferenceServerMessage {
            message: Some(pb::run_inference_server_message::Message::InvocationResponse(
                pb::RunInferenceInvocationResponse {
                    invocation_id: "invoke-1".into(),
                    response: Some(pb::InferenceStreamResponse {
                        response: Some(pb::inference_stream_response::Response::TextPart(
                            pb::InferenceTextStreamPart {
                                text: text.into(),
                                is_final: false,
                            },
                        )),
                        ..Default::default()
                    }),
                },
            )),
        };
        connect::encode_message(&message).unwrap()
    }

    fn rewrite() -> UpstreamRewrite {
        UpstreamRewrite::new(Vec::new(), OfficialCatalog::new(), [0u8; 32])
    }

    fn upstream(
        body: ReceiverStream<Result<Bytes, io::Error>>,
    ) -> impl Stream<Item = Result<Bytes, Infallible>> {
        let body = axum::body::Body::from_stream(body);
        upstream_inference_stream(Box::pin(body.into_data_stream()), rewrite(), IDLE)
    }

    fn is_heartbeat_payload(payload: &Bytes) -> bool {
        matches!(
            pb::RunInferenceServerMessage::decode(payload.as_ref())
                .unwrap()
                .message,
            Some(pb::run_inference_server_message::Message::Heartbeat(_))
        )
    }

    fn is_heartbeat(frame: &Bytes) -> bool {
        let (flags, payload) = connect::decode_frames(frame).unwrap().pop().unwrap();
        assert_eq!(flags, 0, "heartbeat must be an uncompressed data frame");
        is_heartbeat_payload(&payload)
    }

    fn text_of_payload(payload: &Bytes) -> Option<String> {
        match pb::RunInferenceServerMessage::decode(payload.as_ref())
            .unwrap()
            .message?
        {
            pb::run_inference_server_message::Message::InvocationResponse(response) => {
                match response.response?.response? {
                    pb::inference_stream_response::Response::TextPart(part) => Some(part.text),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn text_of(frame: &Bytes) -> Option<String> {
        let (flags, payload) = connect::decode_frames(frame).unwrap().pop().unwrap();
        if flags & connect::END_STREAM_FLAG != 0 {
            return None;
        }
        text_of_payload(&payload)
    }

    fn end_stream_error(frame: &Bytes) -> Option<(String, String)> {
        let (flags, payload) = connect::decode_frames(frame).unwrap().pop().unwrap();
        assert_eq!(flags & connect::END_STREAM_FLAG, connect::END_STREAM_FLAG);
        let value: serde_json::Value = serde_json::from_slice(&payload).ok()?;
        let error = value.get("error")?;
        Some((
            error.get("code")?.as_str()?.to_owned(),
            error
                .get("message")
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .to_owned(),
        ))
    }

    #[test]
    fn heartbeat_frame_decodes_as_a_server_heartbeat() {
        let frame = heartbeat_frame().expect("heartbeat frame");
        assert!(is_heartbeat(&frame));
    }

    #[tokio::test(start_paused = true)]
    async fn idle_local_stream_emits_heartbeats_without_losing_frames() {
        let (sender, receiver) = mpsc::unbounded_channel::<Bytes>();
        let mut stream = Box::pin(local_inference_stream(receiver, IDLE));
        sender.send(text_frame("hello")).unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(text_of(&first).as_deref(), Some("hello"));

        for _ in 0..3 {
            tokio::time::advance(IDLE * 2).await;
            let frame = stream.next().await.unwrap().unwrap();
            assert!(is_heartbeat(&frame), "expected heartbeat, got {frame:?}");
        }

        sender.send(text_frame("world")).unwrap();
        let resumed = stream.next().await.unwrap().unwrap();
        assert_eq!(text_of(&resumed).as_deref(), Some("world"));

        sender.send(connect::encode_end_stream()).unwrap();
        let terminal = stream.next().await.unwrap().unwrap();
        assert_eq!(
            connect::decode_frames(&terminal).unwrap()[0].0 & connect::END_STREAM_FLAG,
            connect::END_STREAM_FLAG
        );
        assert!(
            stream.next().await.is_none(),
            "stream must stop at END_STREAM"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn busy_local_stream_never_injects_a_heartbeat() {
        let (sender, receiver) = mpsc::unbounded_channel::<Bytes>();
        let mut stream = Box::pin(local_inference_stream(receiver, IDLE));
        for index in 0..10 {
            sender.send(text_frame(&format!("chunk-{index}"))).unwrap();
            tokio::time::advance(IDLE / 2).await;
            let frame = stream.next().await.unwrap().unwrap();
            assert_eq!(
                text_of(&frame).as_deref(),
                Some(format!("chunk-{index}").as_str())
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn upstream_heartbeat_lands_on_a_frame_boundary() {
        let frame = text_frame("split-me");
        let (sender, receiver) = tokio_mpsc::channel::<Result<Bytes, io::Error>>(8);
        let mut stream = Box::pin(upstream(ReceiverStream::new(receiver)));

        let split = frame.len() / 2;
        sender.send(Ok(frame.slice(..split))).await.unwrap();
        tokio::task::yield_now().await;
        assert!(
            tokio::time::timeout(Duration::from_millis(1), stream.next())
                .await
                .is_err(),
            "a half frame must not reach the client"
        );

        tokio::time::advance(IDLE * 2).await;
        let beat = stream.next().await.unwrap().unwrap();
        assert!(is_heartbeat(&beat), "idle upstream must heartbeat");

        sender.send(Ok(frame.slice(split..))).await.unwrap();
        let completed = stream.next().await.unwrap().unwrap();
        assert_eq!(text_of(&completed).as_deref(), Some("split-me"));
        drop(sender);

        // Heartbeat first, then the reassembled frame, then END_STREAM.
        let mut seen = vec![beat, completed];
        while let Some(next) = stream.next().await {
            seen.push(next.unwrap());
        }
        let mut all = Vec::new();
        for chunk in &seen {
            all.extend_from_slice(chunk);
        }
        let frames = connect::decode_frames(&all).expect("client byte stream stays decodable");
        assert_eq!(frames.len(), 3, "heartbeat + text + END_STREAM");
        assert!(is_heartbeat_payload(&frames[0].1), "heartbeat must be whole");
        assert_eq!(text_of_payload(&frames[1].1).as_deref(), Some("split-me"));
        assert!(frames[2].0 & connect::END_STREAM_FLAG != 0);
    }

    #[tokio::test(start_paused = true)]
    async fn upstream_error_appends_a_connect_end_stream() {
        let (sender, receiver) = tokio_mpsc::channel::<Result<Bytes, io::Error>>(8);
        let mut stream = Box::pin(upstream(ReceiverStream::new(receiver)));
        sender.send(Ok(text_frame("partial"))).await.unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(text_of(&first).as_deref(), Some("partial"));

        sender
            .send(Err(io::Error::other("connection reset")))
            .await
            .unwrap();
        let terminal = stream.next().await.unwrap().unwrap();
        let (code, message) = end_stream_error(&terminal).expect("END_STREAM with error");
        assert_eq!(code, "unavailable");
        assert!(message.contains("connection reset"), "got {message}");
        assert!(stream.next().await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn upstream_premature_eof_appends_a_connect_end_stream() {
        let (sender, receiver) = tokio_mpsc::channel::<Result<Bytes, io::Error>>(8);
        let mut stream = Box::pin(upstream(ReceiverStream::new(receiver)));
        sender.send(Ok(text_frame("partial"))).await.unwrap();
        assert_eq!(
            text_of(&stream.next().await.unwrap().unwrap()).as_deref(),
            Some("partial")
        );
        drop(sender);
        let terminal = stream.next().await.unwrap().unwrap();
        let (code, message) = end_stream_error(&terminal).expect("END_STREAM with error");
        assert_eq!(code, "unavailable");
        assert!(
            message.contains("without an end-of-stream frame"),
            "got {message}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn upstream_end_stream_is_never_duplicated() {
        let (sender, receiver) = tokio_mpsc::channel::<Result<Bytes, io::Error>>(8);
        let mut stream = Box::pin(upstream(ReceiverStream::new(receiver)));
        sender.send(Ok(text_frame("done"))).await.unwrap();
        sender.send(Ok(connect::encode_end_stream())).await.unwrap();
        drop(sender);
        let mut frames = Vec::new();
        while let Some(next) = stream.next().await {
            frames.push(next.unwrap());
        }
        let ends = frames
            .iter()
            .filter(|frame| {
                connect::decode_frames(frame)
                    .unwrap()
                    .iter()
                    .any(|(flags, _)| flags & connect::END_STREAM_FLAG != 0)
            })
            .count();
        assert_eq!(ends, 1, "exactly one END_STREAM must reach the client");
    }
}
