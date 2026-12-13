//! LLM provider abstraction layer.
//!
//! This module defines the [`Provider`] trait and shared request/response types used by all
//! backends (Anthropic/OpenAI/Gemini/etc).
//!
//! Providers are responsible for:
//! - Translating [`crate::model::Message`] history into provider-specific HTTP requests.
//! - Emitting [`StreamEvent`] values as SSE/HTTP chunks arrive.
//! - Advertising tool schemas to the model (so it can call [`crate::tools`] by name).

pub use crate::model::StreamEvent;
use crate::model::{Message, ThinkingLevel};
use async_trait::async_trait;
use futures::Stream;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};

// ============================================================================
// Provider Capabilities & Trait
// ============================================================================

/// Honest capability descriptor advertised by a [`Provider`] backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCapabilities {
    /// Preserves prior conversation turns (`user`, `assistant`, `toolResult`) across requests.
    pub multi_turn: bool,
    /// Supports structured tool schemas and `ToolCall` / `ToolResult` round-trips.
    pub tool_use: bool,
    /// Uses native wire-level tool-call framing (`true`) rather than prompt-envelope bridging (`false`).
    pub native_tool_wire: bool,
    /// Yields incremental streaming deltas (`true`) rather than a finite batch response (`false`).
    pub streaming: bool,
    /// Accepts multimodal image content blocks (`ContentBlock::Image`).
    pub vision: bool,
    /// Reports authoritative server-side token usage (`true`) rather than client-estimated counts (`false`).
    pub authoritative_usage: bool,
}

impl Default for ProviderCapabilities {
    fn default() -> Self {
        Self {
            multi_turn: true,
            tool_use: true,
            native_tool_wire: true,
            streaming: true,
            vision: true,
            authoritative_usage: true,
        }
    }
}

impl ProviderCapabilities {
    /// Human-readable summary of core agentic capabilities (`multi_turn`, `tool_use`, `streaming`, `vision`).
    #[must_use]
    pub fn summary(self) -> String {
        let mut caps = Vec::with_capacity(4);
        if self.multi_turn {
            caps.push("multi_turn");
        }
        if self.tool_use {
            caps.push("tool_use");
        }
        if self.streaming {
            caps.push("streaming");
        }
        if self.vision {
            caps.push("vision");
        }
        if caps.is_empty() {
            "none".to_string()
        } else {
            caps.join(", ")
        }
    }

    /// Serialize this capability descriptor as a JSON object for machine-readable surfaces.
    #[must_use]
    pub fn to_json(self) -> serde_json::Value {
        serde_json::json!({
            "multi_turn": self.multi_turn,
            "tool_use": self.tool_use,
            "native_tool_wire": self.native_tool_wire,
            "streaming": self.streaming,
            "vision": self.vision,
            "authoritative_usage": self.authoritative_usage,
        })
    }
}

/// An LLM backend capable of streaming assistant output (and tool calls).
///
/// A `Provider` is typically configured for a specific API + model and is used by the agent loop
/// to produce a stream of [`StreamEvent`] updates.
#[async_trait]
pub trait Provider: Send + Sync {
    /// Get the provider name.
    fn name(&self) -> &str;

    /// Get the API type.
    fn api(&self) -> &str;

    /// Get the model identifier used by this provider.
    fn model_id(&self) -> &str;

    /// Honest protocol capability descriptor for this provider backend.
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    /// Catalog pricing for the model this provider serves, when known
    /// (gh #221). The agent prices `usage` on every finished assistant
    /// message with these rates; `None` leaves any provider-reported cost
    /// (e.g. OpenRouter's `usage.cost`) as the only source.
    fn model_cost(&self) -> Option<ModelCost> {
        None
    }

    /// The session-tree budget guarding this provider, if one is attached.
    /// Auxiliary requests inherit this handle instead of starting a fresh cap.
    fn cost_budget(&self) -> Option<&crate::cost::CostBudget> {
        None
    }

    /// Remove only the outer spend guard when rebinding a provider to a new
    /// session. Transport, pricing, and authentication wrappers stay intact.
    #[doc(hidden)]
    fn unguarded_provider(&self) -> Option<Arc<dyn Provider>> {
        None
    }

    /// Start streaming a completion.
    ///
    /// Implementations should yield [`StreamEvent`] items as soon as they are decoded, and should
    /// stop promptly when the request is cancelled.
    async fn stream(
        &self,
        context: &Context<'_>,
        options: &StreamOptions,
    ) -> crate::error::Result<Pin<Box<dyn Stream<Item = crate::error::Result<StreamEvent>> + Send>>>;

    /// Run the provider's *native* server-side compaction over a fully-built
    /// request body and return the raw response JSON (gh #167).
    ///
    /// Only APIs with a real server-side compact endpoint implement this
    /// (currently `openai-responses`, which POSTs the body to the sibling
    /// `…/responses/compact` route). Credentials are resolved host-side from
    /// `options` exactly like [`Provider::stream`]; callers must sanitize
    /// `request_body` before handing it in (see the extension compaction
    /// bridge in `agent.rs`). The default implementation reports the API as
    /// unsupported so callers fail open to summary compaction.
    async fn compact_native(
        &self,
        _request_body: &serde_json::Value,
        _options: &StreamOptions,
    ) -> crate::error::Result<serde_json::Value> {
        Err(crate::error::Error::provider(
            self.name().to_string(),
            format!(
                "provider {} does not implement native compaction (api: {})",
                self.name(),
                self.api()
            ),
        ))
    }
}

/// Apply the session's spending limit at the actual provider boundary. A
/// replacement guard never nests with an old session's guard, so model and
/// session changes cannot charge the same response twice.
pub fn guard_with_cost_budget(
    provider: Arc<dyn Provider>,
    budget: crate::cost::CostBudget,
) -> Arc<dyn Provider> {
    let inner = provider.unguarded_provider().unwrap_or(provider);
    Arc::new(CostGuardedProvider { inner, budget })
}

struct CostGuardedProvider {
    inner: Arc<dyn Provider>,
    budget: crate::cost::CostBudget,
}

#[async_trait]
impl Provider for CostGuardedProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn api(&self) -> &str {
        self.inner.api()
    }

    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    fn model_cost(&self) -> Option<ModelCost> {
        self.inner.model_cost()
    }

    fn cost_budget(&self) -> Option<&crate::cost::CostBudget> {
        Some(&self.budget)
    }

    fn unguarded_provider(&self) -> Option<Arc<dyn Provider>> {
        Some(Arc::clone(&self.inner))
    }

    async fn stream(
        &self,
        context: &Context<'_>,
        options: &StreamOptions,
    ) -> crate::error::Result<Pin<Box<dyn Stream<Item = crate::error::Result<StreamEvent>> + Send>>>
    {
        let attempt = self.budget.start_attempt()?;
        let accounting = CostAccountingOwner::new(CostAccounting {
            attempt: Some(attempt),
            rates: self.inner.model_cost(),
            known_cost: 0.0,
            settled: false,
            failure: None,
        });
        let mut observed_options = options.clone();
        observed_options.usage_observer = Some(accounting.observer());
        let (inner, accounting) = CostMeteredSetup {
            inner: Some(self.inner.stream(context, &observed_options)),
            accounting: Some(accounting),
        }
        .await?;
        Ok(Box::pin(CostMeteredStream {
            inner: Some(inner),
            accounting,
        }))
    }

    async fn compact_native(
        &self,
        request_body: &serde_json::Value,
        options: &StreamOptions,
    ) -> crate::error::Result<serde_json::Value> {
        let attempt = self.budget.start_attempt()?;
        let rates = self.inner.model_cost();
        let known_pricing = rates.is_some();
        let accounting = CostAccountingOwner::new(CostAccounting {
            attempt: Some(attempt),
            rates,
            known_cost: 0.0,
            settled: false,
            failure: None,
        });
        let mut observed_options = options.clone();
        observed_options.usage_observer = Some(accounting.observer());
        let (response, accounting) = CostMeteredSetup {
            inner: Some(self.inner.compact_native(request_body, &observed_options)),
            accounting: Some(accounting),
        }
        .await?;
        if let Some(mut usage) = native_compaction_usage(&response, known_pricing) {
            accounting.observe(&mut usage, true)?;
        } else {
            // A provider may acknowledge usage through the observer alone.
            // Missing response metadata cannot erase that known charge.
            accounting.settle();
        }
        if let Some(error) = accounting.failure() {
            return Err(error);
        }
        Ok(response)
    }
}

/// Read an authoritative bill without guessing from token or tool counts.
/// xAI reports integer USD ticks (10^10 per dollar), including native tool
/// charges and discounts: <https://docs.x.ai/developers/cost-tracking>.
/// Validate every supplied field before accepting either representation; a
/// malformed or conflicting USD amount cannot hide behind a valid tick bill.
#[allow(clippy::cast_precision_loss)] // The ledger stores USD as f64; wire ticks remain validated integers.
pub(crate) fn reported_cost_total(
    usd: Option<&serde_json::Value>,
    ticks: Option<&serde_json::Value>,
) -> std::result::Result<Option<f64>, &'static str> {
    let usd = usd
        .map(|value| {
            value
                .as_f64()
                .filter(|total| total.is_finite() && *total >= 0.0)
                .ok_or("The provider reported an invalid billed total")
        })
        .transpose()?;
    let ticks = ticks
        .map(|value| {
            value
                .as_u64()
                .map(|ticks| ticks as f64 / 10_000_000_000.0)
                .ok_or("The provider reported invalid USD billing ticks")
        })
        .transpose()?;
    match (usd, ticks) {
        (Some(usd), Some(ticks)) => {
            // Integer conversion and division can each round once. Permit
            // only representation noise, not a billing-unit-sized mismatch.
            let tolerance = 2.0 * f64::EPSILON * usd.abs().max(ticks.abs());
            if (usd - ticks).abs() > tolerance {
                return Err("The provider reported conflicting billed totals");
            }
            Ok(Some(ticks))
        }
        (usd, ticks) => Ok(ticks.or(usd)),
    }
}

/// Preserve the distinction between an absent bill and an explicitly invalid
/// null. Keeping these fields on typed usage structs also rejects duplicates.
pub(crate) fn deserialize_reported_cost<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<serde_json::Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    serde_json::Value::deserialize(deserializer).map(Some)
}

/// Decode native Responses compaction billing without turning invalid evidence
/// into a free request. An explicit USD bill is sufficient even if the provider
/// does not supply a usable token breakdown; absent usage preserves observer
/// evidence instead of inventing a final zero.
fn native_compaction_usage(
    response: &serde_json::Value,
    known_pricing: bool,
) -> Option<crate::model::Usage> {
    use crate::model::{BillingTokenCounts, BillingUsage, Usage};

    #[derive(Deserialize)]
    struct CacheWriteDetails {
        ttl_30m_tokens: u64,
        ttl_12h_tokens: u64,
    }

    #[derive(Deserialize)]
    struct InputDetails {
        #[serde(default)]
        cached_tokens: u64,
        #[serde(default)]
        cache_write_tokens: u64,
        #[serde(default)]
        cache_write_tokens_details: Option<CacheWriteDetails>,
        #[serde(default)]
        audio_tokens: u64,
    }

    #[derive(Deserialize)]
    struct OutputDetails {
        #[serde(default)]
        audio_tokens: u64,
    }

    #[derive(Deserialize)]
    struct NativeUsage {
        input_tokens: u64,
        output_tokens: u64,
        #[serde(default)]
        total_tokens: Option<u64>,
        #[serde(default)]
        input_tokens_details: Option<InputDetails>,
        #[serde(default)]
        output_tokens_details: Option<OutputDetails>,
    }

    let raw = response.get("usage")?;
    let unavailable = |reason: &str| Usage {
        billing: Some(BillingUsage::Unavailable {
            reason: reason.to_string(),
        }),
        ..Usage::default()
    };
    match reported_cost_total(raw.get("cost"), raw.get("cost_in_usd_ticks")) {
        Ok(Some(total)) => {
            return Some(Usage {
                billing: Some(BillingUsage::ReportedTotal { total }),
                ..Usage::default()
            });
        }
        Err(reason) => return Some(unavailable(reason)),
        Ok(None) => {}
    }
    let Ok(usage) = serde_json::from_value::<NativeUsage>(raw.clone()) else {
        return Some(unavailable(
            "Native compaction reported invalid token usage",
        ));
    };
    let cached = usage
        .input_tokens_details
        .as_ref()
        .map_or(0, |details| details.cached_tokens);
    let written = usage
        .input_tokens_details
        .as_ref()
        .map_or(0, |details| details.cache_write_tokens);
    let Some(ordinary_input) = usage
        .input_tokens
        .checked_sub(cached)
        .and_then(|remaining| remaining.checked_sub(written))
    else {
        return Some(unavailable(
            "Native compaction reported inconsistent cache usage",
        ));
    };
    let Some(total) = usage.input_tokens.checked_add(usage.output_tokens) else {
        return Some(unavailable(
            "Native compaction reported inconsistent token usage",
        ));
    };
    if usage.total_tokens.is_some_and(|reported| reported != total) {
        return Some(unavailable(
            "Native compaction reported inconsistent token usage",
        ));
    }
    if let Some(details) = usage
        .input_tokens_details
        .as_ref()
        .and_then(|details| details.cache_write_tokens_details.as_ref())
    {
        if details.ttl_30m_tokens.checked_add(details.ttl_12h_tokens) != Some(written) {
            return Some(unavailable(
                "Native compaction reported inconsistent cache write lifetimes",
            ));
        }
        // The catalog has one write rate. Longer-retention writes need a
        // distinct rate, so only an explicit bill above can price them safely.
        if details.ttl_12h_tokens > 0 {
            return Some(unavailable(
                "Native compaction long-retention cache writes require a billed total",
            ));
        }
    }
    if usage
        .input_tokens_details
        .as_ref()
        .is_some_and(|details| details.audio_tokens > 0)
        || usage
            .output_tokens_details
            .as_ref()
            .is_some_and(|details| details.audio_tokens > 0)
    {
        // Native compaction does not define an exclusive audio/cache billing
        // partition. Charge an explicit USD bill above, or refuse to price
        // these units as text and silently bypass the session's spending cap.
        return Some(unavailable(
            "Native compaction audio usage requires a billed total",
        ));
    }
    let text = BillingTokenCounts {
        input: ordinary_input,
        output: usage.output_tokens,
        cache_read: cached,
        cache_write: written,
    };
    Some(Usage {
        input: text.input,
        output: text.output,
        cache_read: cached,
        cache_write: written,
        total_tokens: total,
        // Known prices or genuinely zero work establish a final bill. Unknown
        // prices do not turn positive token counts into an authoritative zero
        // that could refund an earlier acknowledged USD amount.
        billing: (known_pricing || total == 0).then_some(BillingUsage::Tokens {
            text,
            audio: BillingTokenCounts::default(),
            reported_total: None,
        }),
        ..Usage::default()
    })
}

/// A provider can publish acknowledged cumulative usage without adding a
/// public stream event. Only token/cost data crosses this boundary. The
/// request owner closes the observer before returning or being dropped;
/// retained clones cannot charge a later request or reopen settled billing.
#[derive(Clone)]
pub struct UsageObserver {
    accounting: Arc<std::sync::Mutex<CostAccounting>>,
}

impl UsageObserver {
    pub fn observe(&self, usage: &crate::model::Usage) -> crate::error::Result<()> {
        self.accounting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .observe(&mut usage.clone(), false)
    }

    /// A complete bill can replace a provisional estimate before the public
    /// terminal event is consumed. Keep the attempt open for trailing usage
    /// and source cleanup; its owner still performs the only settlement.
    pub(crate) fn observe_authoritative(
        &self,
        usage: &mut crate::model::Usage,
    ) -> crate::error::Result<()> {
        self.accounting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .observe_snapshot(usage, false, true)
    }
}

impl std::fmt::Debug for UsageObserver {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("UsageObserver")
    }
}

struct CostAccounting {
    attempt: Option<crate::cost::CostAttempt>,
    rates: Option<ModelCost>,
    known_cost: f64,
    settled: bool,
    failure: Option<String>,
}

impl CostAccounting {
    fn observe(
        &mut self,
        usage: &mut crate::model::Usage,
        terminal: bool,
    ) -> crate::error::Result<()> {
        self.observe_snapshot(usage, terminal, terminal)
    }

    fn observe_snapshot(
        &mut self,
        usage: &mut crate::model::Usage,
        terminal: bool,
        authoritative: bool,
    ) -> crate::error::Result<()> {
        if self.settled {
            return Ok(());
        }
        if let Some(error) = self.failure() {
            return Err(error);
        }
        let result = self.observe_usage(usage, terminal, authoritative);
        if let Err(error) = &result {
            self.failure = Some(error.to_string());
        }
        if terminal {
            // Install the authoritative bill and close under the same lock.
            // A retained observer cannot race in another provisional amount
            // between final pricing and settlement.
            self.settle();
        }
        result
    }

    fn observe_usage(
        &mut self,
        usage: &mut crate::model::Usage,
        terminal: bool,
        authoritative: bool,
    ) -> crate::error::Result<()> {
        // Invalid numeric evidence must quarantine the account before any
        // pricing fallback can erase it. NaN stays internal to the ledger;
        // explicit failure metadata is safe to persist and replay.
        if !usage.cost.total.is_finite() || usage.cost.total < 0.0 {
            usage.billing = Some(crate::model::BillingUsage::Unavailable {
                reason: "The provider reported an invalid billed total".to_string(),
            });
            usage.cost = crate::model::Cost::default();
            self.known_cost = f64::NAN;
            return self
                .attempt
                .as_mut()
                .expect("active cost attempt")
                .observe(f64::NAN);
        }
        let priced = if let Some(rates) = &self.rates {
            rates.price_usage(usage)
        } else if usage.billing.is_some() {
            // An explicit bill or failure is meaningful even for an otherwise
            // unpriced provider. Unknown audio rates still fail checked pricing.
            ModelCost::default().price_usage(usage)
        } else {
            Ok(())
        };
        if let Err(error) = priced {
            self.known_cost = f64::NAN;
            let _ = self
                .attempt
                .as_mut()
                .expect("active cost attempt")
                .observe(f64::NAN);
            return Err(error);
        }
        if !usage.cost.total.is_finite() || usage.cost.total < 0.0 {
            self.known_cost = f64::NAN;
            return self
                .attempt
                .as_mut()
                .expect("active cost attempt")
                .observe(f64::NAN);
        }
        let authoritative =
            authoritative && (usage.cost.total > 0.0 || usage.has_explicit_billing());
        self.remember_cost(usage.cost.total, authoritative);
        if terminal {
            Ok(())
        } else {
            // The parent must own known partial usage before this stream can
            // be interrupted or its child process reaped. Terminal billing
            // replaces this estimate rather than charging it a second time.
            let attempt = self.attempt.as_mut().expect("active cost attempt");
            if authoritative {
                attempt.observe_authoritative(self.known_cost)
            } else {
                attempt.observe(self.known_cost)
            }
        }
    }

    fn remember_cost(&mut self, cost: f64, authoritative_terminal: bool) {
        if self.known_cost.is_finite() && (authoritative_terminal || cost > self.known_cost) {
            self.known_cost = cost;
        }
    }

    fn failure(&self) -> Option<crate::error::Error> {
        self.failure.as_ref().map(|message| {
            // Stream errors are flattened into assistant messages. Retain the
            // terminal marker so recovery cannot replay an unacknowledged bill.
            crate::error::Error::session_persistence(format!(
                "model cost accounting failed: {message}"
            ))
        })
    }

    fn settle(&mut self) {
        if !self.settled {
            self.settled = true;
            // Release remote accounting resources even if an adapter retains
            // observer clones after the request owner has finished.
            let mut attempt = self.attempt.take().expect("active cost attempt");
            if let Err(error) = attempt.finish(self.known_cost) {
                // A valid final bill can still lose its journal or parent
                // acknowledgement. Retain that failure for the request owner:
                // quarantining only the next request would publish success
                // for a charge which was not durably acknowledged.
                if self.failure.is_none() {
                    self.failure = Some(error.to_string());
                }
                tracing::warn!(%error, "provider spend accounting failed; budget quarantined");
            }
        }
    }
}

/// Exactly one owner settles the attempt, even when observer clones outlive it.
struct CostAccountingOwner {
    accounting: Arc<std::sync::Mutex<CostAccounting>>,
}

impl CostAccountingOwner {
    fn new(accounting: CostAccounting) -> Self {
        Self {
            accounting: Arc::new(std::sync::Mutex::new(accounting)),
        }
    }

    fn observer(&self) -> UsageObserver {
        UsageObserver {
            accounting: Arc::clone(&self.accounting),
        }
    }

    fn observe(&self, usage: &mut crate::model::Usage, terminal: bool) -> crate::error::Result<()> {
        self.accounting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .observe(usage, terminal)
    }

    fn failure(&self) -> Option<crate::error::Error> {
        self.accounting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .failure()
    }

    fn settle(&self) {
        self.accounting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .settle();
    }
}

impl Drop for CostAccountingOwner {
    fn drop(&mut self) {
        self.settle();
    }
}

type BoxedProviderStream = Pin<Box<dyn Stream<Item = crate::error::Result<StreamEvent>> + Send>>;

/// Drop the provider's request future before the accounting owner. Its cleanup
/// can still report usage, including native compaction or stream setup which
/// never produced a public result. The caller owns final response accounting.
struct CostMeteredSetup<'a, T> {
    inner: Option<Pin<Box<dyn std::future::Future<Output = crate::error::Result<T>> + Send + 'a>>>,
    accounting: Option<CostAccountingOwner>,
}

impl<T> std::future::Future for CostMeteredSetup<'_, T> {
    type Output = crate::error::Result<(T, CostAccountingOwner)>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        let result = self
            .inner
            .as_mut()
            .expect("active provider setup")
            .as_mut()
            .poll(cx);
        if result.is_pending()
            && self
                .accounting
                .as_ref()
                .and_then(CostAccountingOwner::failure)
                .is_none()
        {
            return Poll::Pending;
        }
        drop(self.inner.take());
        let accounting = self
            .accounting
            .take()
            .expect("provider setup accounting owner");
        if let Some(error) = accounting.failure() {
            // A ready stream may itself publish usage during cleanup.
            drop(result);
            drop(accounting);
            return Poll::Ready(Err(error));
        }
        match result {
            Poll::Ready(Ok(result)) => Poll::Ready(Ok((result, accounting))),
            Poll::Ready(Err(error)) => {
                drop(accounting);
                Poll::Ready(Err(error))
            }
            Poll::Pending => {
                unreachable!("pending setup without an accounting error returned above")
            }
        }
    }
}

impl<T> Drop for CostMeteredSetup<'_, T> {
    fn drop(&mut self) {
        drop(self.inner.take());
        drop(self.accounting.take());
    }
}

/// Owns accounting through source cleanup. Usage snapshots update the shared
/// budget immediately, including frames that produce no public stream event.
struct CostMeteredStream {
    inner: Option<BoxedProviderStream>,
    accounting: CostAccountingOwner,
}

impl Stream for CostMeteredStream {
    type Item = crate::error::Result<StreamEvent>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        if self.inner.is_none() {
            return Poll::Ready(None);
        }
        if let Some(error) = self.accounting.failure() {
            drop(self.inner.take());
            self.accounting.settle();
            return Poll::Ready(Some(Err(error)));
        }
        let item = self
            .inner
            .as_mut()
            .expect("active provider stream")
            .as_mut()
            .poll_next(cx);
        match item {
            Poll::Ready(Some(Ok(mut event))) => {
                let terminal =
                    matches!(&event, StreamEvent::Done { .. } | StreamEvent::Error { .. });
                if terminal {
                    drop(self.inner.take());
                }
                let observed = match &mut event {
                    StreamEvent::Start { partial } => {
                        self.accounting.observe(&mut partial.usage, false)
                    }
                    StreamEvent::Snapshot { partial, .. } => self
                        .accounting
                        .observe(&mut Arc::make_mut(partial).usage, false),
                    StreamEvent::Done { message, .. } => {
                        self.accounting.observe(&mut message.usage, true)
                    }
                    StreamEvent::Error { error, .. } => {
                        self.accounting.observe(&mut error.usage, true)
                    }
                    _ => self.accounting.failure().map_or(Ok(()), Err),
                };
                if let Err(error) = observed {
                    drop(self.inner.take());
                    self.accounting.settle();
                    return Poll::Ready(Some(Err(error)));
                }
                if terminal {
                    self.accounting.settle();
                    // Preserve an existing failed/aborted provider outcome,
                    // but never publish successful completion after final
                    // billing settlement failed.
                    if matches!(&event, StreamEvent::Done { .. })
                        && let Some(error) = self.accounting.failure()
                    {
                        return Poll::Ready(Some(Err(error)));
                    }
                }
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(None) => {
                drop(self.inner.take());
                self.accounting.settle();
                Poll::Ready(self.accounting.failure().map(Err))
            }
            Poll::Ready(Some(Err(error))) => {
                drop(self.inner.take());
                let error = self.accounting.failure().unwrap_or(error);
                self.accounting.settle();
                Poll::Ready(Some(Err(error)))
            }
            Poll::Pending => {
                if let Some(error) = self.accounting.failure() {
                    drop(self.inner.take());
                    self.accounting.settle();
                    Poll::Ready(Some(Err(error)))
                } else {
                    Poll::Pending
                }
            }
        }
    }
}

impl Drop for CostMeteredStream {
    fn drop(&mut self) {
        drop(self.inner.take());
        self.accounting.settle();
    }
}

// ============================================================================
// Context
// ============================================================================

/// Inputs to a single completion request.
///
/// The agent loop builds a `Context` from the current session state and tool registry, then hands
/// it to a [`Provider`] implementation to perform provider-specific request encoding.
///
/// Uses [`Cow`] for `messages` and `tools` to avoid deep-cloning the full conversation history on
/// every turn when no mutation is needed (the common case).
#[derive(Debug, Clone)]
pub struct Context<'a> {
    /// Provider-specific system prompt content.
    ///
    /// Uses [`Cow`] to borrow from `AgentConfig.system_prompt` on every turn without
    /// cloning.  Providers that need an owned `String` can call `.into_owned()`.
    pub system_prompt: Option<Cow<'a, str>>,
    /// Conversation history (user/assistant/tool results).
    pub messages: Cow<'a, [Message]>,
    /// Tool definitions available to the model for this request.
    pub tools: Cow<'a, [ToolDef]>,
}

impl Default for Context<'_> {
    fn default() -> Self {
        Self {
            system_prompt: None,
            messages: Cow::Owned(Vec::new()),
            tools: Cow::Owned(Vec::new()),
        }
    }
}

impl Context<'_> {
    /// Create a `Context` with fully-owned data (no borrowing).
    ///
    /// Convenient for tests and one-off callers that already have owned vectors.
    pub fn owned(
        system_prompt: Option<String>,
        messages: Vec<Message>,
        tools: Vec<ToolDef>,
    ) -> Context<'static> {
        Context {
            system_prompt: system_prompt.map(Cow::Owned),
            messages: Cow::Owned(messages),
            tools: Cow::Owned(tools),
        }
    }
}

// ============================================================================
// Tool Definition
// ============================================================================

/// A tool definition exposed to the model.
///
/// Providers translate this struct into the backend's tool/schema representation (typically JSON
/// Schema) so the model can emit tool calls that the host executes locally.
#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value, // JSON Schema
}

pub(crate) const PI_TOOL_CALL_OPEN: &str = "<pi_tool_call>";
pub(crate) const PI_TOOL_CALL_CLOSE: &str = "</pi_tool_call>";

const PROMPT_TOOL_INSTRUCTIONS_PREFIX: &str =
    "You have access to the following local tools (JSON Schema):\n";
const PROMPT_TOOL_INSTRUCTIONS_BEFORE_CALL: &str =
    "\n\nWhen you need to invoke one or more tools, emit each invocation inside an exact `";
const PROMPT_TOOL_INSTRUCTIONS_EXAMPLE: &str =
    "{\"id\":\"call_1\",\"name\":\"<tool_name>\",\"arguments\":{...}}";
const PROMPT_TOOL_INSTRUCTIONS_AFTER_CALL: &str = "` tag with valid JSON matching the tool's `parameters` schema, then stop and wait for the tool result.";
pub(crate) const PROMPT_TOOL_INSTRUCTIONS_OVERHEAD_BYTES: usize = PROMPT_TOOL_INSTRUCTIONS_PREFIX
    .len()
    + PROMPT_TOOL_INSTRUCTIONS_BEFORE_CALL.len()
    + PI_TOOL_CALL_OPEN.len()
    + PROMPT_TOOL_INSTRUCTIONS_EXAMPLE.len()
    + PI_TOOL_CALL_CLOSE.len()
    + PROMPT_TOOL_INSTRUCTIONS_AFTER_CALL.len();

pub(crate) fn format_prompt_tool_instructions(tools: &[ToolDef]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let catalog = serde_json::to_string(
        &tools
            .iter()
            .map(|tool| {
                serde_json::json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect::<Vec<_>>(),
    )
    .unwrap_or_else(|_| "[]".to_string());
    format!(
        "{PROMPT_TOOL_INSTRUCTIONS_PREFIX}{catalog}{PROMPT_TOOL_INSTRUCTIONS_BEFORE_CALL}\
         {PI_TOOL_CALL_OPEN}{PROMPT_TOOL_INSTRUCTIONS_EXAMPLE}{PI_TOOL_CALL_CLOSE}\
         {PROMPT_TOOL_INSTRUCTIONS_AFTER_CALL}"
    )
}

pub(crate) fn parse_prompt_tool_call_json(
    raw_json: &str,
    allowed_tools: &std::collections::HashSet<String>,
    fallback_index: usize,
) -> Option<crate::model::ToolCall> {
    use crate::providers::openai::parse_unique_json_value;

    let parsed = parse_unique_json_value(raw_json.trim()).ok()?;
    let obj = parsed.as_object()?;
    let name = obj.get("name")?.as_str()?.trim();
    if name.is_empty() || !allowed_tools.contains(name) {
        return None;
    }
    let arguments = match obj.get("arguments") {
        Some(val @ serde_json::Value::Object(_)) => val.clone(),
        Some(serde_json::Value::String(raw_args)) => parse_unique_json_value(raw_args)
            .ok()
            .filter(serde_json::Value::is_object)?,
        None => serde_json::json!({}),
        _ => return None,
    };
    let id = obj
        .get("id")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map_or_else(
            || format!("pi_call_{fallback_index}"),
            std::string::ToString::to_string,
        );
    Some(crate::model::ToolCall {
        id,
        name: name.to_string(),
        arguments,
        thought_signature: None,
    })
}

pub(crate) fn extract_prompt_tool_calls(
    raw: &str,
    allowed_tools: &std::collections::HashSet<String>,
) -> (String, Vec<crate::model::ToolCall>) {
    let mut parser = PromptToolCallParser::default();
    parser.push(raw);
    let mut prose = String::with_capacity(raw.len());
    let mut calls = Vec::new();
    while let Some(part) = parser.next(allowed_tools, true) {
        match part {
            PromptToolCallPart::Text(text) => prose.push_str(&text),
            PromptToolCallPart::ToolCall(call) => calls.push(call),
        }
    }
    (prose, calls)
}

pub(crate) enum PromptToolCallPart {
    Text(String),
    ToolCall(crate::model::ToolCall),
}

/// Decode the prompt bridge incrementally, sharing the same framing rules for
/// batch and streaming providers. A closing tag inside a JSON string is data,
/// including when a quote, escape, or tag is split across provider deltas.
///
/// Scan each envelope byte once. Consumed prefixes are compacted once per push,
/// not once per call, so a large argument or many calls in one delta cannot
/// cause repeated scans or shifts of the entire pending response.
#[derive(Default)]
pub(crate) struct PromptToolCallParser {
    buffer: String,
    consumed: usize,
    scanned: usize,
    in_envelope: bool,
    in_string: bool,
    escaped: bool,
    calls: usize,
}

impl PromptToolCallParser {
    pub(crate) fn push(&mut self, delta: &str) {
        if self.consumed > 0 {
            self.buffer.drain(..self.consumed);
            self.scanned = self.scanned.saturating_sub(self.consumed);
            self.consumed = 0;
        }
        self.buffer.push_str(delta);
    }

    fn consume(&mut self, end: usize) {
        self.consumed = end;
        self.scanned = end;
        self.in_envelope = false;
        self.in_string = false;
        self.escaped = false;
        if end == self.buffer.len() {
            self.buffer.clear();
            self.consumed = 0;
            self.scanned = 0;
        }
    }

    fn text_until(&mut self, end: usize) -> Option<PromptToolCallPart> {
        if end == self.consumed {
            return None;
        }
        let text = self.buffer[self.consumed..end].to_string();
        self.consume(end);
        Some(PromptToolCallPart::Text(text))
    }

    pub(crate) fn next(
        &mut self,
        allowed_tools: &std::collections::HashSet<String>,
        flush_incomplete: bool,
    ) -> Option<PromptToolCallPart> {
        if allowed_tools.is_empty() {
            return self.text_until(self.buffer.len());
        }
        if !self.in_envelope {
            let pending = &self.buffer[self.consumed..];
            if let Some(open) = pending.find(PI_TOOL_CALL_OPEN) {
                if open > 0 {
                    return self.text_until(self.consumed + open);
                }
                self.in_envelope = true;
                self.scanned = self.consumed + PI_TOOL_CALL_OPEN.len();
            } else {
                // Retain only a possible opening-tag suffix. Tags are ASCII,
                // so any matching suffix starts on a UTF-8 boundary.
                let held = if flush_incomplete {
                    0
                } else {
                    (1..PI_TOOL_CALL_OPEN.len())
                        .rev()
                        .find(|&len| {
                            pending
                                .as_bytes()
                                .ends_with(&PI_TOOL_CALL_OPEN.as_bytes()[..len])
                        })
                        .unwrap_or(0)
                };
                return self.text_until(self.buffer.len() - held);
            }
        }

        while self.scanned < self.buffer.len() {
            let byte = self.buffer.as_bytes()[self.scanned];
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
            } else if byte == b'"' {
                self.in_string = true;
            } else if byte == b'<' {
                let remaining = &self.buffer.as_bytes()[self.scanned..];
                if remaining.starts_with(PI_TOOL_CALL_CLOSE.as_bytes()) {
                    let end = self.scanned + PI_TOOL_CALL_CLOSE.len();
                    let payload =
                        &self.buffer[self.consumed + PI_TOOL_CALL_OPEN.len()..self.scanned];
                    if let Some(call) = parse_prompt_tool_call_json(
                        payload,
                        allowed_tools,
                        self.calls.saturating_add(1),
                    ) {
                        self.calls = self.calls.saturating_add(1);
                        self.consume(end);
                        return Some(PromptToolCallPart::ToolCall(call));
                    }
                    return self.text_until(end);
                }
                if !flush_incomplete && PI_TOOL_CALL_CLOSE.as_bytes().starts_with(remaining) {
                    return None;
                }
            }
            self.scanned += 1;
        }
        if flush_incomplete {
            self.text_until(self.buffer.len())
        } else {
            None
        }
    }
}

// ============================================================================
// Before-Provider-Request Hook
// ============================================================================

/// Event handed to a [`BeforeProviderRequestHook`] just before a provider
/// sends its fully-built HTTP request body (gh #167 / bd-1q31s).
///
/// `payload` is the provider-specific request body exactly as it would be
/// serialized onto the wire. Auth headers are deliberately **not** part of
/// this event: credentials stay reachable only through their dedicated,
/// capability-gated surfaces.
#[derive(Debug, Clone, serde::Serialize)]
pub struct BeforeProviderRequestEvent {
    pub provider: String,
    pub api: String,
    pub model: String,
    #[serde(rename = "baseUrl")]
    pub base_url: String,
    pub payload: serde_json::Value,
}

type BeforeProviderRequestFn = dyn Fn(
        BeforeProviderRequestEvent,
    ) -> Pin<Box<dyn std::future::Future<Output = Option<serde_json::Value>> + Send>>
    + Send
    + Sync;

/// Host-provided interceptor that may rewrite a provider request body.
///
/// It runs before the body is sent. Returning `None` keeps the original body;
/// returning `Some(value)` proposes a replacement, which the provider must
/// validate before use (fail-open to the original on rejection).
#[derive(Clone)]
pub struct BeforeProviderRequestHook(std::sync::Arc<BeforeProviderRequestFn>);

impl BeforeProviderRequestHook {
    pub fn new<F>(hook: F) -> Self
    where
        F: Fn(
                BeforeProviderRequestEvent,
            )
                -> Pin<Box<dyn std::future::Future<Output = Option<serde_json::Value>> + Send>>
            + Send
            + Sync
            + 'static,
    {
        Self(std::sync::Arc::new(hook))
    }

    /// Offer the request body for rewriting. `None` means "keep the original".
    pub async fn rewrite(&self, event: BeforeProviderRequestEvent) -> Option<serde_json::Value> {
        (self.0)(event).await
    }
}

impl std::fmt::Debug for BeforeProviderRequestHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BeforeProviderRequestHook")
    }
}

// ============================================================================
// Stream Options
// ============================================================================

/// Options that control streaming completion behavior.
///
/// Most options are passed through to the provider request (temperature, max tokens, headers).
/// Some fields are Pi-specific conveniences (e.g. `session_id` for logging/correlation).
#[derive(Debug, Clone, Default)]
pub struct StreamOptions {
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub api_key: Option<String>,
    pub cache_retention: CacheRetention,
    pub session_id: Option<String>,
    /// Cache-affinity key serialized as `prompt_cache_key` on OpenAI-shaped
    /// requests (chat completions, Azure, Responses). OpenAI-compatible
    /// backends route a request to a prompt-cache shard by prefix hash
    /// combined with this key; without it some stacks give streamed requests
    /// no cache affinity at all. Session-scoped by default (see
    /// `app::resolve_prompt_cache_key`); `None` omits the field so the wire
    /// format is unchanged for backends that reject unknown params.
    pub prompt_cache_key: Option<String>,
    /// Requested service tier (`/fast` sets `"priority"`). Only backends that
    /// honor a tier receive it: OpenAI, Codex and OpenRouter as
    /// `service_tier` (see [`openai_service_tier`]), and direct Anthropic,
    /// which realizes only `priority`, as `speed: "fast"`. Every other
    /// provider ignores it, so the request is unchanged there.
    pub service_tier: Option<String>,
    pub headers: HashMap<String, String>,
    pub thinking_level: Option<ThinkingLevel>,
    pub thinking_budgets: Option<ThinkingBudgets>,
    /// Optional `before_provider_request` interceptor (gh #167 / bd-1q31s).
    pub before_provider_request: Option<BeforeProviderRequestHook>,
    /// Report cumulative provider-acknowledged usage independently of public
    /// stream events. Installed per attempt by the spending guard; providers
    /// must not estimate usage from generated text or share it across requests.
    #[doc(hidden)]
    pub usage_observer: Option<UsageObserver>,
}

/// Recognized serving tiers. Catalog metadata describes support only; it
/// never selects a tier or changes the operator's current request options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServiceTier {
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
    Ultrafast,
}

impl ServiceTier {
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Default,
        Self::Flex,
        Self::Scale,
        Self::Priority,
        Self::Ultrafast,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Default => "default",
            Self::Flex => "flex",
            Self::Scale => "scale",
            Self::Priority => "priority",
            Self::Ultrafast => "ultrafast",
        }
    }

    /// Parse only canonical wire identifiers, never provider-supplied text.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|tier| tier.as_str() == value)
    }
}

/// Decide support from the actual transport and its model-scoped catalog.
/// Custom OpenAI routes must explicitly advertise a tier. A matching model
/// name alone never grants a request field to an unrelated provider.
#[must_use]
pub fn supports_service_tier(
    provider: &str,
    api: &str,
    tier: ServiceTier,
    advertised: Option<&[ServiceTier]>,
) -> bool {
    if provider == "anthropic" && api == "anthropic-messages" {
        return tier == ServiceTier::Priority;
    }
    if tier == ServiceTier::Auto
        || !matches!(
            api,
            "openai-completions" | "openai-responses" | "openai-codex-responses"
        )
        // These providers own different controls or reject service_tier.
        || matches!(provider, "fireworks" | "github-copilot")
    {
        return false;
    }
    let reported = advertised.is_some_and(|tiers| tiers.contains(&tier));
    if api == "openai-codex-responses" {
        if tier == ServiceTier::Ultrafast {
            return reported;
        }
        if matches!(tier, ServiceTier::Priority | ServiceTier::Scale)
            && advertised.is_some_and(|tiers| !tiers.is_empty())
        {
            return reported;
        }
    }
    match provider {
        "openai" => true,
        "openai-codex" => tier != ServiceTier::Ultrafast || reported,
        "openrouter" => {
            matches!(
                tier,
                ServiceTier::Flex | ServiceTier::Scale | ServiceTier::Priority
            ) || (tier == ServiceTier::Ultrafast && reported)
        }
        _ => reported,
    }
}

/// The `service_tier` value this OpenAI-shaped request may carry. Unknown
/// tiers and `auto` are omitted, as are undeclared custom-route capabilities.
/// The provider rechecks on every request, including after model switches.
pub fn openai_service_tier(
    provider: &str,
    api: &str,
    tier: Option<&str>,
    advertised: Option<&[ServiceTier]>,
) -> Option<String> {
    let tier = ServiceTier::parse(tier?)?;
    (matches!(
        api,
        "openai-completions" | "openai-responses" | "openai-codex-responses"
    ) && supports_service_tier(provider, api, tier, advertised))
    .then(|| tier.as_str().to_string())
}

/// Shared `/fast` grammar for both terminal frontends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceTierCommand {
    Toggle,
    On,
    Off,
    Status,
    Set(ServiceTier),
}

impl ServiceTierCommand {
    pub const USAGE: &str = "Usage: /fast [on|off|status|default|flex|scale|priority|ultrafast]";

    #[must_use]
    pub fn parse(args: &str) -> Option<Self> {
        match args.trim().to_ascii_lowercase().as_str() {
            "" | "toggle" => Some(Self::Toggle),
            "on" => Some(Self::On),
            "off" | "none" | "auto" => Some(Self::Off),
            "status" => Some(Self::Status),
            "ultra" => Some(Self::Set(ServiceTier::Ultrafast)),
            value => ServiceTier::parse(value).map(Self::Set),
        }
    }

    /// Update only the live selection. Unsupported requests leave the old
    /// choice intact; catalog refresh and model switches never select a tier.
    pub fn apply(
        self,
        selected: &mut Option<String>,
        provider: &str,
        api: &str,
        advertised: Option<&[ServiceTier]>,
    ) -> String {
        let current = selected.as_deref().and_then(ServiceTier::parse);
        let enabled = current.is_some_and(|tier| tier != ServiceTier::Auto);
        let realization = |tier: ServiceTier| {
            if provider == "anthropic" && tier == ServiceTier::Priority {
                "speed=fast, on models that offer it".to_string()
            } else {
                format!("service_tier={}", tier.as_str())
            }
        };
        if self == Self::Status {
            return match current.filter(|tier| *tier != ServiceTier::Auto) {
                Some(tier) if supports_service_tier(provider, api, tier, advertised) => {
                    format!("Fast mode is on ({provider}: {}).", realization(tier))
                }
                Some(tier) => format!(
                    "Service tier {} is selected, but unavailable for the current {provider} model; the request field is omitted.",
                    tier.as_str()
                ),
                None => "Fast mode is off.".to_string(),
            };
        }
        if self == Self::Off || (self == Self::Toggle && enabled) {
            *selected = None;
            return "Fast mode disabled.".to_string();
        }
        let tier = match self {
            Self::Set(tier) => tier,
            Self::On => current
                .filter(|tier| matches!(tier, ServiceTier::Priority | ServiceTier::Ultrafast))
                .unwrap_or(ServiceTier::Priority),
            _ => ServiceTier::Priority,
        };
        if !supports_service_tier(provider, api, tier, advertised) {
            return format!(
                "Service tier {} is unavailable for the current {provider} model. Refresh its catalog or configure serviceTiers in models.json; the selection was not changed.",
                tier.as_str()
            );
        }
        *selected = Some(tier.as_str().to_string());
        format!(
            "Fast mode enabled ({provider}: {}). Serving tiers can have different prices.",
            realization(tier)
        )
    }
}

/// Cache retention policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CacheRetention {
    #[default]
    None,
    /// Provider-managed short-lived caching (provider-specific semantics).
    Short,
    /// Provider-managed long-lived caching (e.g. ~1 hour TTL on Anthropic).
    Long,
}

/// Custom thinking token budgets per level.
#[derive(Debug, Clone)]
pub struct ThinkingBudgets {
    pub minimal: u32,
    pub low: u32,
    pub medium: u32,
    pub high: u32,
    pub xhigh: u32,
    pub max: u32,
}

impl Default for ThinkingBudgets {
    fn default() -> Self {
        Self {
            minimal: 1024,
            low: 2048,
            medium: 8192,
            high: 16384,
            xhigh: 32768, // Default to double high, or model max? Let's pick a reasonable default.
            max: 65536,
        }
    }
}

// ============================================================================
// Model Definition
// ============================================================================

/// A model definition loaded from the models registry.
///
/// This struct is used to drive provider selection, request limits (context window/max tokens),
/// and cost accounting.
#[derive(Debug, Clone, Serialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub api: String,
    pub provider: String,
    pub base_url: String,
    pub reasoning: bool,
    pub input: Vec<InputType>,
    pub cost: ModelCost,
    pub context_window: u32,
    pub max_tokens: u32,
    pub headers: HashMap<String, String>,
}

/// Input types supported by a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InputType {
    Text,
    Image,
    /// Inline video input (`ContentBlock::Media` with a `video/*` MIME type).
    /// Declared by Gemini-family models (gh #212).
    Video,
    /// Inline audio input (`ContentBlock::Media` with an `audio/*` MIME type).
    /// Declared by Gemini-family models (gh #212).
    Audio,
}

impl InputType {
    /// Catalog spelling of this input type (`"text"`, `"image"`, `"video"`,
    /// `"audio"`) — the inverse of [`InputType::parse`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }

    /// Parse a catalog / `models.json` / extension-registration input type.
    /// Unknown labels return `None` so callers can decide between dropping
    /// and warning.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "text" => Some(Self::Text),
            "image" => Some(Self::Image),
            "video" => Some(Self::Video),
            "audio" => Some(Self::Audio),
            _ => None,
        }
    }
}

/// Audio prices per million billable tokens. An absent rate is unknown;
/// `Some(0.0)` explicitly declares a free bucket. Unknown audio is never
/// silently charged at the text rate.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AudioModelCost {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
}

/// Model pricing per million tokens. Legacy fields price text; an explicit
/// billing partition can additionally price audio without changing the token
/// counts used for context-window management.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ModelCost {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioModelCost>,
}

impl ModelCost {
    /// Legacy zero text rates do not prove known pricing, but explicit audio
    /// metadata must survive the provider wrapper even for a free model.
    #[must_use]
    pub fn is_priced(&self) -> bool {
        [self.input, self.output, self.cache_read, self.cache_write]
            .iter()
            .any(|rate| *rate > 0.0)
            || self.audio.as_ref().is_some_and(|audio| {
                [
                    audio.input,
                    audio.output,
                    audio.cache_read,
                    audio.cache_write,
                ]
                .iter()
                .any(Option::is_some)
            })
    }

    /// Price the provider's billing evidence without confusing billable units
    /// with context tokens. Explicit bills, including zero, are authoritative.
    /// Legacy usage retains its established text-only pricing semantics.
    ///
    /// Missing or invalid accounting is an error and remains explicit in the
    /// serializable usage record. The spend guard quarantines the account
    /// while retaining known partial spend instead of inventing a zero bill.
    pub fn price_usage(&self, usage: &mut crate::model::Usage) -> crate::error::Result<()> {
        let priced = match usage.billing.as_ref() {
            Some(crate::model::BillingUsage::Tokens {
                text,
                audio,
                reported_total,
            }) => self.price_billing_tokens(*text, *audio, *reported_total),
            Some(crate::model::BillingUsage::ReportedTotal { total }) => Self::checked_bill(*total)
                .map(|total| crate::model::Cost {
                    total,
                    ..Default::default()
                }),
            Some(crate::model::BillingUsage::Unavailable { reason }) => {
                Err(crate::error::Error::session(format!(
                    "model cost accounting is unavailable: {reason}"
                )))
            }
            None => Self::checked_bill(usage.cost.total).and_then(|total| {
                self.price_billing_tokens(
                    crate::model::BillingTokenCounts {
                        input: usage.input,
                        output: usage.output,
                        cache_read: usage.cache_read,
                        cache_write: usage.cache_write,
                    },
                    crate::model::BillingTokenCounts::default(),
                    (total > 0.0).then_some(total),
                )
            }),
        };
        match priced {
            Ok(cost) => {
                usage.cost = cost;
                Ok(())
            }
            Err(error) => {
                if !matches!(
                    usage.billing,
                    Some(crate::model::BillingUsage::Unavailable { .. })
                ) {
                    usage.billing = Some(crate::model::BillingUsage::Unavailable {
                        reason: error.to_string(),
                    });
                }
                // Do not expose NaN/Infinity through session or RPC JSON.
                if [
                    usage.cost.input,
                    usage.cost.output,
                    usage.cost.cache_read,
                    usage.cost.cache_write,
                    usage.cost.total,
                ]
                .iter()
                .any(|cost| !cost.is_finite() || *cost < 0.0)
                {
                    usage.cost = crate::model::Cost::default();
                }
                Err(error)
            }
        }
    }

    fn checked_bill(total: f64) -> crate::error::Result<f64> {
        if total.is_finite() && total >= 0.0 {
            Ok(total)
        } else {
            Err(crate::error::Error::session(
                "model cost accounting has an invalid billed total",
            ))
        }
    }

    #[allow(clippy::cast_precision_loss)] // Practical token counts fit precisely enough in f64.
    fn price_bucket(rate: Option<f64>, tokens: u64) -> crate::error::Result<f64> {
        if tokens == 0 {
            return Ok(0.0);
        }
        let rate = rate.filter(|rate| rate.is_finite() && *rate >= 0.0)
            .ok_or_else(|| crate::error::Error::session("model cost accounting requires a finite nonnegative rate for every used billing bucket"))?;
        Self::checked_bill((rate / 1_000_000.0) * tokens as f64)
    }

    fn price_billing_tokens(
        &self,
        text: crate::model::BillingTokenCounts,
        audio: crate::model::BillingTokenCounts,
        reported_total: Option<f64>,
    ) -> crate::error::Result<crate::model::Cost> {
        let reported_total = reported_total.map(Self::checked_bill).transpose()?;
        let audio_rates = self.audio.as_ref();
        let components: crate::error::Result<_> = (|| {
            let input = Self::price_bucket(Some(self.input), text.input)?
                + Self::price_bucket(audio_rates.and_then(|rates| rates.input), audio.input)?;
            let output = Self::price_bucket(Some(self.output), text.output)?
                + Self::price_bucket(audio_rates.and_then(|rates| rates.output), audio.output)?;
            let cache_read = Self::price_bucket(Some(self.cache_read), text.cache_read)?
                + Self::price_bucket(
                    audio_rates.and_then(|rates| rates.cache_read),
                    audio.cache_read,
                )?;
            let cache_write = Self::price_bucket(Some(self.cache_write), text.cache_write)?
                + Self::price_bucket(
                    audio_rates.and_then(|rates| rates.cache_write),
                    audio.cache_write,
                )?;
            let total = Self::checked_bill(input + output + cache_read + cache_write)?;
            Ok(crate::model::Cost {
                input,
                output,
                cache_read,
                cache_write,
                total,
            })
        })();
        match (components, reported_total) {
            (Ok(mut cost), reported_total) => {
                if let Some(total) = reported_total {
                    cost.total = total;
                }
                Ok(cost)
            }
            // A trustworthy bill can still enforce a cap when catalog rates
            // cannot supply a trustworthy component breakdown.
            (Err(_), Some(total)) => Ok(crate::model::Cost {
                total,
                ..Default::default()
            }),
            (Err(error), None) => Err(error),
        }
    }
}

impl Model {
    /// Human-facing label for status messages: the `provider/id` identity,
    /// followed by the catalog/`models.json` `name` when it says something the
    /// id does not (`deepseek/deepseek-v4-pro (DeepSeek V4 Pro)`). The identity
    /// stays first so anything matching on `provider/id` keeps working;
    /// selection and lookup never read this (gh #214; upstream shows
    /// `name || id` in its model-switch status).
    pub fn display_label(&self) -> String {
        let identity = format!("{}/{}", self.provider, self.id);
        let name = self.name.trim();
        if name.is_empty() || name == self.id || name == identity {
            identity
        } else {
            format!("{identity} ({name})")
        }
    }

    /// The model as the status line shows it, following OMP's model segment:
    /// the catalog/`models.json` name, else the id, with a leading "Claude "
    /// dropped because the provider is already evident ("Opus 4.6").
    pub fn status_label(&self) -> String {
        let name = self.name.trim();
        let label = if name.is_empty() {
            self.id.as_str()
        } else {
            name
        };
        label.strip_prefix("Claude ").unwrap_or(label).to_string()
    }

    /// Calculate cost for usage.
    #[allow(clippy::cast_precision_loss)] // Token counts within practical range won't lose precision
    pub fn calculate_cost(
        &self,
        input: u64,
        output: u64,
        cache_read: u64,
        cache_write: u64,
    ) -> f64 {
        let input_cost = (self.cost.input / 1_000_000.0) * input as f64;
        let output_cost = (self.cost.output / 1_000_000.0) * output as f64;
        let cache_read_cost = (self.cost.cache_read / 1_000_000.0) * cache_read as f64;
        let cache_write_cost = (self.cost.cache_write / 1_000_000.0) * cache_write as f64;
        input_cost + output_cost + cache_read_cost + cache_write_cost
    }
}

// ============================================================================
// Known APIs and Providers
// ============================================================================

/// Known API types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Api {
    AnthropicMessages,
    OpenAICompletions,
    OpenAIResponses,
    OpenAICodexResponses,
    AzureOpenAIResponses,
    BedrockConverseStream,
    GoogleGenerativeAI,
    GoogleGeminiCli,
    GoogleVertex,
    Custom(String),
}

impl std::fmt::Display for Api {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AnthropicMessages => write!(f, "anthropic-messages"),
            Self::OpenAICompletions => write!(f, "openai-completions"),
            Self::OpenAIResponses => write!(f, "openai-responses"),
            Self::OpenAICodexResponses => write!(f, "openai-codex-responses"),
            Self::AzureOpenAIResponses => write!(f, "azure-openai-responses"),
            Self::BedrockConverseStream => write!(f, "bedrock-converse-stream"),
            Self::GoogleGenerativeAI => write!(f, "google-generative-ai"),
            Self::GoogleGeminiCli => write!(f, "google-gemini-cli"),
            Self::GoogleVertex => write!(f, "google-vertex"),
            Self::Custom(s) => write!(f, "{s}"),
        }
    }
}

impl std::str::FromStr for Api {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "anthropic-messages" => Ok(Self::AnthropicMessages),
            "openai-completions" => Ok(Self::OpenAICompletions),
            "openai-responses" => Ok(Self::OpenAIResponses),
            "openai-codex-responses" => Ok(Self::OpenAICodexResponses),
            "azure-openai-responses" => Ok(Self::AzureOpenAIResponses),
            "bedrock-converse-stream" => Ok(Self::BedrockConverseStream),
            "google-generative-ai" => Ok(Self::GoogleGenerativeAI),
            "google-gemini-cli" => Ok(Self::GoogleGeminiCli),
            "google-vertex" => Ok(Self::GoogleVertex),
            other if !other.is_empty() => Ok(Self::Custom(other.to_string())),
            _ => Err("API identifier cannot be empty".to_string()),
        }
    }
}

/// Known providers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)] // These are proper names/brands
pub enum KnownProvider {
    Anthropic,
    OpenAI,
    Google,
    GoogleVertex,
    AmazonBedrock,
    AzureOpenAI,
    GithubCopilot,
    XAI,
    Groq,
    Cerebras,
    OpenRouter,
    Mistral,
    Custom(String),
}

impl std::fmt::Display for KnownProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Anthropic => write!(f, "anthropic"),
            Self::OpenAI => write!(f, "openai"),
            Self::Google => write!(f, "google"),
            Self::GoogleVertex => write!(f, "google-vertex"),
            Self::AmazonBedrock => write!(f, "amazon-bedrock"),
            Self::AzureOpenAI => write!(f, "azure-openai"),
            Self::GithubCopilot => write!(f, "github-copilot"),
            Self::XAI => write!(f, "xai"),
            Self::Groq => write!(f, "groq"),
            Self::Cerebras => write!(f, "cerebras"),
            Self::OpenRouter => write!(f, "openrouter"),
            Self::Mistral => write!(f, "mistral"),
            Self::Custom(s) => write!(f, "{s}"),
        }
    }
}

impl std::str::FromStr for KnownProvider {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "anthropic" => Ok(Self::Anthropic),
            "openai" => Ok(Self::OpenAI),
            "google" => Ok(Self::Google),
            "google-vertex" => Ok(Self::GoogleVertex),
            "amazon-bedrock" => Ok(Self::AmazonBedrock),
            "azure-openai" | "azure" | "azure-cognitive-services" => Ok(Self::AzureOpenAI),
            "github-copilot" => Ok(Self::GithubCopilot),
            "xai" => Ok(Self::XAI),
            "groq" => Ok(Self::Groq),
            "cerebras" => Ok(Self::Cerebras),
            "openrouter" => Ok(Self::OpenRouter),
            "mistral" => Ok(Self::Mistral),
            other if !other.is_empty() => Ok(Self::Custom(other.to_string())),
            _ => Err("Provider identifier cannot be empty".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt as _;

    #[test]
    fn prompt_tool_tags_in_arguments_survive_every_stream_boundary() {
        let allowed = std::collections::HashSet::from(["write".to_string()]);
        let arguments = serde_json::json!({
            "path": "src/例.rs",
            "content": "literal </pi_tool_call> and <pi_tool_call>; quote: \"; slash: \\; 雪 🦀",
            "nested": [{"value": "\\\"</pi_tool_call>"}]
        });
        let first = serde_json::json!({"name": "write", "arguments": arguments});
        let second = serde_json::json!({
            "name": "write",
            "arguments": serde_json::to_string(&arguments).expect("encoded arguments")
        });
        let raw = format!(
            "Before 雪 {PI_TOOL_CALL_OPEN}{first}{PI_TOOL_CALL_CLOSE} between \
             {PI_TOOL_CALL_OPEN}{second}{PI_TOOL_CALL_CLOSE} after 🦀"
        );
        let (batch_prose, batch_calls) = extract_prompt_tool_calls(&raw, &allowed);
        assert_eq!(batch_prose, "Before 雪  between  after 🦀");
        assert_eq!(batch_calls.len(), 2);
        assert_eq!(batch_calls[0].arguments, arguments);
        assert_eq!(batch_calls[1].arguments, arguments);

        for split in (0..=raw.len()).filter(|&index| raw.is_char_boundary(index)) {
            let mut parser = PromptToolCallParser::default();
            let mut prose = String::new();
            let mut calls = Vec::new();
            for (chunk, flush) in [(&raw[..split], false), (&raw[split..], false), ("", true)] {
                parser.push(chunk);
                while let Some(part) = parser.next(&allowed, flush) {
                    match part {
                        PromptToolCallPart::Text(text) => prose.push_str(&text),
                        PromptToolCallPart::ToolCall(call) => calls.push(call),
                    }
                }
            }
            assert_eq!(prose, batch_prose, "split {split}");
            assert_eq!(calls.len(), 2, "split {split}");
            for (index, call) in calls.iter().enumerate() {
                assert_eq!(call.id, format!("pi_call_{}", index + 1));
                assert_eq!(call.name, "write");
                assert_eq!(call.arguments, arguments, "split {split}");
            }
        }
    }

    #[test]
    fn ambiguous_prompt_tool_fields_stay_text() {
        let allowed = std::collections::HashSet::from(["echo".to_string()]);
        for payload in [
            r#"{"name":"other","name":"echo","arguments":{}}"#,
            r#"{"name":"echo","arguments":{"items":[{"text":1,"te\u0078t":2}]}}"#,
            r#"{"name":"echo","arguments":"{\"text\":1,\"text\":2}"}"#,
        ] {
            let text = format!("{PI_TOOL_CALL_OPEN}{payload}{PI_TOOL_CALL_CLOSE}");
            let valid = r#"{"name":"echo","arguments":{"text":"ok"}}"#;
            let mixed = format!("{text} {PI_TOOL_CALL_OPEN}{valid}{PI_TOOL_CALL_CLOSE}");
            let (prose, calls) = extract_prompt_tool_calls(&mixed, &allowed);
            assert_eq!(prose, format!("{text} "));
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].id, "pi_call_1");
            assert_eq!(calls[0].arguments, serde_json::json!({"text": "ok"}));
        }
        let valid = r#"{"name":"echo","arguments":{"items":[{"text":1},{"text":2}]}}"#;
        let call = parse_prompt_tool_call_json(valid, &allowed, 1).expect("separate objects");
        assert_eq!(
            call.arguments["items"],
            serde_json::json!([{"text":1},{"text":2}])
        );
    }

    #[test]
    fn prompt_tool_invalid_and_unfinished_envelopes_remain_text() {
        let allowed = std::collections::HashSet::from(["write".to_string()]);
        for raw in [
            "<pi_tool_",
            "<pi_tool_call>{\"name\":\"write\",\"arguments\":{}}",
            "<pi_tool_call>{\"name\":\"write\",\"arguments\":{\"text\":\"unfinished </pi_tool_call>",
            "<pi_tool_call>{\"name\":\"write\",\"arguments\":[]}</pi_tool_call>",
            "<pi_tool_call>{\"name\":\"unknown\",\"arguments\":{}}</pi_tool_call>",
            "<pi_tool_call>not JSON</pi_tool_call>",
            "plain text </pi_tool_call> 雪",
        ] {
            let (prose, calls) = extract_prompt_tool_calls(raw, &allowed);
            assert_eq!(prose, raw);
            assert!(calls.is_empty());
        }
        let valid = "<pi_tool_call>{\"name\":\"write\",\"arguments\":{}}</pi_tool_call>";
        let (prose, calls) = extract_prompt_tool_calls(valid, &std::collections::HashSet::new());
        assert_eq!(prose, valid);
        assert!(calls.is_empty(), "unadvertised calls stay inert");
    }

    #[test]
    fn service_tier_wire_policy_requires_supported_transport_and_explicit_relay_metadata() {
        let advertised = [ServiceTier::Ultrafast, ServiceTier::Flex];
        for api in ["openai-completions", "openai-responses"] {
            assert_eq!(
                openai_service_tier("relay", api, Some("ultrafast"), None),
                None
            );
            assert_eq!(
                openai_service_tier("relay", api, Some("ultrafast"), Some(&advertised)),
                Some("ultrafast".to_string())
            );
            assert_eq!(
                openai_service_tier("relay", api, Some("priority"), Some(&advertised)),
                None
            );
            for unknown in ["future-tier", "ULTRAFAST", "ultrafast ", "auto"] {
                assert_eq!(
                    openai_service_tier("openai", api, Some(unknown), Some(&advertised)),
                    None
                );
            }
        }
        for (provider, api) in [
            ("relay", "anthropic-messages"),
            ("relay", "google-generative-ai"),
            ("github-copilot", "openai-completions"),
            ("fireworks", "openai-completions"),
        ] {
            assert_eq!(
                openai_service_tier(provider, api, Some("ultrafast"), Some(&advertised)),
                None
            );
        }
        assert_eq!(
            openai_service_tier("openai", "openai-responses", Some("ultrafast"), None),
            Some("ultrafast".to_string())
        );
    }

    #[test]
    fn codex_advertisements_gate_ultrafast_and_reported_priority() {
        let api = "openai-codex-responses";
        let advertised = [ServiceTier::Ultrafast];
        assert_eq!(
            openai_service_tier("openai-codex", api, Some("ultrafast"), None),
            None
        );
        assert_eq!(
            openai_service_tier("openai-codex", api, Some("priority"), None),
            Some("priority".to_string())
        );
        assert_eq!(
            openai_service_tier("openai-codex", api, Some("priority"), Some(&[])),
            Some("priority".to_string())
        );
        assert_eq!(
            openai_service_tier("openai-codex", api, Some("priority"), Some(&advertised)),
            None
        );
        assert_eq!(
            openai_service_tier("openai-codex", api, Some("ultrafast"), Some(&advertised)),
            Some("ultrafast".to_string())
        );
        for tier in ["default", "flex"] {
            assert_eq!(
                openai_service_tier("openai-codex", api, Some(tier), Some(&advertised)),
                Some(tier.to_string())
            );
        }
    }

    #[test]
    fn fast_commands_preserve_explicit_tiers_and_refuse_without_changing_selection() {
        let advertised = [ServiceTier::Priority, ServiceTier::Ultrafast];
        let mut selected = None;
        ServiceTierCommand::parse("ULTRAFAST").unwrap().apply(
            &mut selected,
            "relay",
            "openai-responses",
            Some(&advertised),
        );
        assert_eq!(selected.as_deref(), Some("ultrafast"));
        ServiceTierCommand::On.apply(
            &mut selected,
            "relay",
            "openai-responses",
            Some(&advertised),
        );
        assert_eq!(selected.as_deref(), Some("ultrafast"));
        let refused = ServiceTierCommand::Set(ServiceTier::Flex).apply(
            &mut selected,
            "relay",
            "openai-responses",
            Some(&advertised),
        );
        assert!(refused.contains("unavailable"));
        assert_eq!(selected.as_deref(), Some("ultrafast"));
        let status =
            ServiceTierCommand::Status.apply(&mut selected, "relay", "openai-responses", None);
        assert!(status.contains("omitted"));
        assert_eq!(selected.as_deref(), Some("ultrafast"));
        ServiceTierCommand::Off.apply(&mut selected, "relay", "openai-responses", None);
        assert_eq!(selected, None);
        assert_eq!(
            ServiceTierCommand::parse("ultra"),
            Some(ServiceTierCommand::Set(ServiceTier::Ultrafast))
        );
        assert_eq!(ServiceTierCommand::parse("ultrafast extra"), None);
    }

    struct SpendProbe {
        calls: std::sync::atomic::AtomicUsize,
        events: Vec<StreamEvent>,
        rates: Option<ModelCost>,
        native_cost: Option<serde_json::Value>,
        native_response: Option<serde_json::Value>,
    }

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait]
    impl Provider for SpendProbe {
        fn name(&self) -> &str {
            "spend-probe"
        }
        fn api(&self) -> &str {
            "test"
        }
        fn model_id(&self) -> &str {
            "metered"
        }
        fn model_cost(&self) -> Option<ModelCost> {
            self.rates.clone()
        }

        async fn stream(
            &self,
            _context: &Context<'_>,
            _options: &StreamOptions,
        ) -> crate::error::Result<
            Pin<Box<dyn Stream<Item = crate::error::Result<StreamEvent>> + Send>>,
        > {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Box::pin(futures::stream::iter(
                self.events.clone().into_iter().map(Ok),
            )))
        }

        async fn compact_native(
            &self,
            _request_body: &serde_json::Value,
            _options: &StreamOptions,
        ) -> crate::error::Result<serde_json::Value> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(response) = &self.native_response {
                return Ok(response.clone());
            }
            let mut response = serde_json::json!({"usage": {
                "input_tokens": 1_000_000,
                "input_tokens_details": {"cached_tokens": 250_000},
                "output_tokens": 500_000,
                "total_tokens": 1_500_000
            }});
            if let Some(cost) = &self.native_cost {
                response["usage"]["cost"] = cost.clone();
            }
            Ok(response)
        }
    }

    fn cost_message(cost: f64, input: u64) -> crate::model::AssistantMessage {
        crate::model::AssistantMessage {
            content: vec![],
            api: "test".to_string(),
            provider: "spend-probe".to_string(),
            model: "metered".to_string(),
            usage: crate::model::Usage {
                input,
                cost: crate::model::Cost {
                    total: cost,
                    ..Default::default()
                },
                ..Default::default()
            },
            stop_reason: crate::model::StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        }
    }

    fn spend_probe(events: Vec<StreamEvent>, rates: Option<ModelCost>) -> Arc<SpendProbe> {
        Arc::new(SpendProbe {
            calls: std::sync::atomic::AtomicUsize::new(0),
            events,
            rates,
            native_cost: None,
            native_response: None,
        })
    }

    mod usage_observation {
        use super::*;
        use crate::failover::{
            FallbackOn, RetryPolicy, TerminalReason, TurnDecision, TurnOutcome, TurnProgress,
        };
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Copy)]
        enum Mode {
            SetupPending,
            SetupError,
            Pending,
            Error,
            Eof,
            Done,
            Invalid,
            NativeMalformed,
            NativeZero,
            NativeTicks,
            NativeTicksZero,
            NativeTicksMalformed,
            NativeUnpriced,
        }

        struct DropUsage {
            observer: UsageObserver,
            cost: f64,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for DropUsage {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                let _ = self.observer.observe(&cost_message(self.cost, 0).usage);
            }
        }

        struct Probe {
            mode: Mode,
            observer: Mutex<Option<UsageObserver>>,
            drops: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl Provider for Probe {
            fn name(&self) -> &str {
                "usage-probe"
            }
            fn api(&self) -> &str {
                "test"
            }
            fn model_id(&self) -> &str {
                "observed"
            }

            async fn stream(
                &self,
                _context: &Context<'_>,
                options: &StreamOptions,
            ) -> crate::error::Result<BoxedProviderStream> {
                let observer = options
                    .usage_observer
                    .clone()
                    .expect("per-attempt observer");
                *self.observer.lock().unwrap() = Some(observer.clone());
                observer.observe(&cost_message(0.5, 0).usage)?;
                let setup = matches!(self.mode, Mode::SetupPending | Mode::SetupError);
                let cleanup = DropUsage {
                    observer,
                    cost: if setup { 0.75 } else { 1.25 },
                    drops: Arc::clone(&self.drops),
                };
                if setup {
                    let _cleanup = cleanup;
                    if matches!(self.mode, Mode::SetupPending) {
                        std::future::pending::<()>().await;
                    }
                    return Err(crate::error::Error::api("setup failed"));
                }
                Ok(Box::pin(ObservedStream {
                    mode: self.mode,
                    cleanup,
                }))
            }

            async fn compact_native(
                &self,
                _request_body: &serde_json::Value,
                options: &StreamOptions,
            ) -> crate::error::Result<serde_json::Value> {
                let observer = options
                    .usage_observer
                    .clone()
                    .expect("per-attempt native compaction observer");
                *self.observer.lock().unwrap() = Some(observer.clone());
                observer.observe(&cost_message(0.5, 0).usage)?;
                let _cleanup = DropUsage {
                    observer: observer.clone(),
                    cost: 0.75,
                    drops: Arc::clone(&self.drops),
                };
                match self.mode {
                    Mode::SetupPending => std::future::pending().await,
                    Mode::SetupError => Err(crate::error::Error::api("compact request failed")),
                    Mode::Eof => Ok(serde_json::json!({"output": []})),
                    Mode::Done => Ok(serde_json::json!({"usage": {"cost": 0.25}})),
                    Mode::NativeTicks => Ok(serde_json::json!({"usage": {
                        "cost_in_usd_ticks": 2_500_000_000_u64
                    }})),
                    Mode::NativeTicksZero => Ok(serde_json::json!({"usage": {
                        "cost_in_usd_ticks": 0
                    }})),
                    Mode::NativeTicksMalformed => Ok(serde_json::json!({"usage": {
                        "cost": 0,
                        "cost_in_usd_ticks": "invalid"
                    }})),
                    Mode::NativeZero => Ok(serde_json::json!({"usage": {
                        "input_tokens": 0,
                        "output_tokens": 0
                    }})),
                    Mode::NativeUnpriced => Ok(serde_json::json!({"usage": {
                        "input_tokens": 100,
                        "output_tokens": 20
                    }})),
                    Mode::NativeMalformed => Ok(serde_json::json!({"usage": {
                        "input_tokens": -1,
                        "output_tokens": 0
                    }})),
                    Mode::Invalid => {
                        let _ = observer.observe(&cost_message(f64::NAN, 0).usage);
                        std::future::pending().await
                    }
                    _ => unreachable!("stream-only fixture"),
                }
            }
        }

        struct ObservedStream {
            mode: Mode,
            cleanup: DropUsage,
        }

        impl Stream for ObservedStream {
            type Item = crate::error::Result<StreamEvent>;

            fn poll_next(
                self: Pin<&mut Self>,
                _cx: &mut TaskContext<'_>,
            ) -> Poll<Option<Self::Item>> {
                self.cleanup
                    .observer
                    .observe(&cost_message(1.0, 0).usage)
                    .unwrap();
                match self.mode {
                    Mode::Pending => Poll::Pending,
                    Mode::Error => Poll::Ready(Some(Err(crate::error::Error::api("wire failed")))),
                    Mode::Eof => Poll::Ready(None),
                    Mode::Done => Poll::Ready(Some(Ok(StreamEvent::Done {
                        reason: crate::model::StopReason::Stop,
                        message: cost_message(0.25, 0),
                    }))),
                    Mode::Invalid => {
                        // Even an adapter that ignores observer failure must
                        // not hide invalid acknowledged billing with Pending.
                        let _ = self
                            .cleanup
                            .observer
                            .observe(&cost_message(f64::NAN, 0).usage);
                        Poll::Pending
                    }
                    Mode::SetupPending
                    | Mode::SetupError
                    | Mode::NativeMalformed
                    | Mode::NativeZero
                    | Mode::NativeTicks
                    | Mode::NativeTicksZero
                    | Mode::NativeTicksMalformed
                    | Mode::NativeUnpriced => unreachable!("request-only fixture"),
                }
            }
        }

        fn probe(mode: Mode) -> Arc<Probe> {
            Arc::new(Probe {
                mode,
                observer: Mutex::new(None),
                drops: Arc::new(AtomicUsize::new(0)),
            })
        }

        struct LostFinalAck {
            parent: crate::cost::CostBudget,
            finishes: Arc<AtomicUsize>,
        }

        struct LostFinalAckAttempt {
            parent: crate::cost::CostBudget,
            attempt: crate::cost::CostAttempt,
            finishes: Arc<AtomicUsize>,
        }

        impl crate::cost::CostRemote for LostFinalAck {
            fn snapshot(&self) -> crate::error::Result<crate::cost::CostSnapshot> {
                self.parent.refresh()
            }

            fn record(&self, cost: f64) -> crate::error::Result<crate::cost::CostSnapshot> {
                self.parent.record(cost)?;
                Ok(self.parent.snapshot())
            }

            fn start_attempt(
                &self,
            ) -> crate::error::Result<(
                crate::cost::CostSnapshot,
                Box<dyn crate::cost::CostRemoteAttempt>,
            )> {
                let attempt = self.parent.start_attempt()?;
                Ok((
                    self.parent.snapshot(),
                    Box::new(LostFinalAckAttempt {
                        parent: self.parent.clone(),
                        attempt,
                        finishes: Arc::clone(&self.finishes),
                    }),
                ))
            }
        }

        impl crate::cost::CostRemoteAttempt for LostFinalAckAttempt {
            fn observe(&mut self, cost: f64) -> crate::error::Result<crate::cost::CostSnapshot> {
                self.attempt.observe(cost)?;
                Ok(self.parent.snapshot())
            }

            fn observe_authoritative(
                &mut self,
                cost: f64,
            ) -> crate::error::Result<crate::cost::CostSnapshot> {
                self.attempt.observe_authoritative(cost)?;
                Ok(self.parent.snapshot())
            }

            fn finish(
                &mut self,
                cost: Option<f64>,
                _deadline: Option<std::time::Instant>,
            ) -> crate::error::Result<crate::cost::CostSnapshot> {
                self.finishes.fetch_add(1, Ordering::SeqCst);
                self.attempt.finish(cost.unwrap_or(f64::NAN))?;
                // The parent really settled this attempt. Losing only its
                // acknowledgement must neither publish success nor replay it.
                Err(crate::error::Error::session("final billing ACK was lost"))
            }
        }

        fn lost_final_ack_budget() -> (
            crate::cost::CostBudget,
            crate::cost::CostBudget,
            Arc<AtomicUsize>,
        ) {
            let parent = crate::cost::CostBudget::new(None, Some(10.0), 0.0).unwrap();
            let finishes = Arc::new(AtomicUsize::new(0));
            let child = crate::cost::CostBudget::remote(Arc::new(LostFinalAck {
                parent: parent.clone(),
                finishes: Arc::clone(&finishes),
            }))
            .unwrap();
            (child, parent, finishes)
        }

        fn recovery_decision(outcome: TurnOutcome<'_>) -> TurnDecision {
            let policy = RetryPolicy {
                model_fallback: true,
                fallback_on: FallbackOn::Any,
                max_retries: 3,
                max_failovers_per_turn: 3,
                base_delay_ms: 1,
                max_delay_ms: 1,
            };
            let progress = TurnProgress {
                retry_count: 0,
                failovers_this_turn: 0,
                stream_can_retry: true,
            };
            crate::failover::decide(outcome, &progress, &policy, None)
        }

        fn assert_settlement_failure_is_terminal(error: &crate::error::Error) {
            assert!(error.is_session_persistence());
            // The agent builds this message from a failed stream item.
            // Recovery must retain the same decision after that flattening.
            let mut message = cost_message(0.0, 0);
            message.stop_reason = crate::model::StopReason::Error;
            message.error_message = Some(error.to_string());
            for outcome in [TurnOutcome::Failed(error), TurnOutcome::Completed(&message)] {
                assert_eq!(
                    recovery_decision(outcome),
                    TurnDecision::Terminal(TerminalReason::SessionPersistence)
                );
                assert!(
                    !crate::failover::is_credential_rate_limit(outcome),
                    "a lost billing acknowledgement must not penalize a credential"
                );
            }
        }

        #[test]
        fn final_charge_ack_failure_cannot_publish_success_or_clean_eof() {
            futures::executor::block_on(async {
                for native in [false, true] {
                    for mode in [Mode::Done, Mode::Eof] {
                        let (child, parent, finishes) = lost_final_ack_budget();
                        let probe = probe(mode);
                        let provider = guard_with_cost_budget(probe.clone(), child.clone());
                        let error = if native {
                            provider
                                .compact_native(&serde_json::json!({}), &StreamOptions::default())
                                .await
                                .expect_err("native response requires final billing ACK")
                        } else {
                            let mut stream = provider
                                .stream(&Context::default(), &StreamOptions::default())
                                .await
                                .unwrap();
                            let error = stream
                                .next()
                                .await
                                .expect("clean EOF must expose failed final settlement")
                                .expect_err("Done requires final billing ACK");
                            assert!(stream.next().await.is_none(), "one terminal error only");
                            error
                        };
                        assert_settlement_failure_is_terminal(&error);
                        assert!(error.to_string().contains("final billing ACK was lost"));
                        let expected = if matches!(mode, Mode::Done) {
                            0.25
                        } else if native {
                            0.75
                        } else {
                            1.25
                        };
                        assert_closed(&probe, &parent, expected);
                        assert!(matches!(
                            child.admit(),
                            Err(crate::error::Error::Session(_))
                        ));
                        assert!(
                            provider
                                .stream(&Context::default(), &StreamOptions::default())
                                .await
                                .is_err()
                        );
                        drop(provider);
                        assert_eq!(finishes.load(Ordering::SeqCst), 1);
                        assert_eq!(probe.drops.load(Ordering::SeqCst), 1);
                    }
                }
            });
        }

        #[test]
        fn final_charge_ack_failure_preserves_provider_error_and_abort_outcomes() {
            futures::executor::block_on(async {
                for (reason, diagnostic, decision) in [
                    (
                        crate::model::StopReason::Error,
                        "HTTP 401: unauthorized; quota exceeded",
                        TurnDecision::Finish { success: false },
                    ),
                    (
                        crate::model::StopReason::Aborted,
                        "original provider outcome",
                        TurnDecision::Terminal(TerminalReason::Aborted),
                    ),
                ] {
                    let (child, parent, finishes) = lost_final_ack_budget();
                    let mut message = cost_message(0.25, 0);
                    message.stop_reason = reason;
                    message.error_message = Some(diagnostic.to_string());
                    let probe = spend_probe(
                        vec![StreamEvent::Error {
                            reason,
                            error: message,
                        }],
                        None,
                    );
                    let provider = guard_with_cost_budget(probe, child.clone());
                    let mut stream = provider
                        .stream(&Context::default(), &StreamOptions::default())
                        .await
                        .unwrap();
                    let event = stream.next().await.unwrap().expect("retain failed outcome");
                    let StreamEvent::Error {
                        reason: actual,
                        error,
                    } = event
                    else {
                        panic!("provider failure must not become success or a different event");
                    };
                    assert_eq!(actual, reason);
                    assert_eq!(error.stop_reason, reason);
                    assert_eq!(error.error_message.as_deref(), Some(diagnostic));
                    assert_eq!(recovery_decision(TurnOutcome::Completed(&error)), decision);
                    assert!(!crate::failover::is_credential_rate_limit(
                        TurnOutcome::Completed(&error)
                    ));
                    assert!(stream.next().await.is_none());
                    assert_eq!(parent.spent(), 0.25);
                    assert_eq!(parent.snapshot().pending, 0.0);
                    assert!(matches!(
                        child.admit(),
                        Err(crate::error::Error::Session(_))
                    ));
                    assert_eq!(finishes.load(Ordering::SeqCst), 1);
                }
                for mode in [Mode::SetupError, Mode::Error] {
                    let (child, parent, finishes) = lost_final_ack_budget();
                    let probe = probe(mode);
                    let provider = guard_with_cost_budget(probe.clone(), child.clone());
                    let error = match provider
                        .stream(&Context::default(), &StreamOptions::default())
                        .await
                    {
                        Ok(mut stream) => stream.next().await.unwrap().unwrap_err(),
                        Err(error) => error,
                    };
                    let expected = if matches!(mode, Mode::SetupError) {
                        "setup failed"
                    } else {
                        "wire failed"
                    };
                    assert!(
                        matches!(error, crate::error::Error::Api(message) if message == expected)
                    );
                    assert_closed(
                        &probe,
                        &parent,
                        if matches!(mode, Mode::SetupError) {
                            0.75
                        } else {
                            1.25
                        },
                    );
                    assert!(matches!(
                        child.admit(),
                        Err(crate::error::Error::Session(_))
                    ));
                    assert_eq!(finishes.load(Ordering::SeqCst), 1);
                }
            });
        }

        #[test]
        fn cancelled_requests_settle_once_even_when_final_ack_is_lost() {
            for native in [false, true] {
                let (child, parent, finishes) = lost_final_ack_budget();
                let probe = probe(Mode::SetupPending);
                let provider = guard_with_cost_budget(probe.clone(), child.clone());
                let context = Context::default();
                let options = StreamOptions::default();
                let body = serde_json::json!({});
                let mut cx = TaskContext::from_waker(futures::task::noop_waker_ref());
                if native {
                    let mut request = Box::pin(provider.compact_native(&body, &options));
                    assert!(std::future::Future::poll(request.as_mut(), &mut cx).is_pending());
                    drop(request);
                } else {
                    let mut request = Box::pin(provider.stream(&context, &options));
                    assert!(std::future::Future::poll(request.as_mut(), &mut cx).is_pending());
                    drop(request);
                }
                assert_closed(&probe, &parent, 0.75);
                assert!(matches!(
                    child.admit(),
                    Err(crate::error::Error::Session(_))
                ));
                drop(provider);
                assert_eq!(finishes.load(Ordering::SeqCst), 1);
            }
        }

        #[test]
        fn final_charge_journal_failure_rejects_a_successful_native_response() {
            let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .unwrap();
            let directory = tempfile::tempdir().unwrap();
            let owner = crate::agent_cx::AgentCx::for_testing_with_io();
            let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
            let mut session =
                crate::session::Session::create_with_dir(Some(directory.path().to_path_buf()));
            budget.checkpoint(&mut session).unwrap();
            runtime.block_on(session.save()).unwrap();
            budget
                .acknowledge_saved_session(&session, owner.cx())
                .unwrap();
            assert!(budget.registration_checkpoint_needed(&session).unwrap());
            budget.checkpoint(&mut session).unwrap();
            runtime.block_on(session.save()).unwrap();
            budget
                .acknowledge_saved_session(&session, owner.cx())
                .unwrap();
            assert!(!budget.registration_checkpoint_needed(&session).unwrap());
            let path = session.path.clone().unwrap();
            let session_dir = path.parent().expect("session dir");
            let transcript = std::fs::read(&path).unwrap();
            let lock = std::fs::read_dir(session_dir)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .find(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| {
                            name.starts_with(".pi-cost-") && name.ends_with(".json.lock")
                        })
                })
                .expect("registered journal lock");
            std::fs::rename(&lock, session_dir.join("retained-journal-lock")).unwrap();
            std::fs::create_dir(&lock).unwrap();

            let probe = probe(Mode::Done);
            let provider = guard_with_cost_budget(probe.clone(), budget.clone());
            let error = runtime
                .block_on(
                    provider.compact_native(&serde_json::json!({}), &StreamOptions::default()),
                )
                .expect_err("journal refusal must not publish a successful response");
            assert_settlement_failure_is_terminal(&error);
            assert!(error.to_string().contains("model cost accounting failed"));
            assert_closed(&probe, &budget, 0.25);
            assert!(matches!(
                budget.admit(),
                Err(crate::error::Error::Session(_))
            ));
            assert_eq!(std::fs::read(&path).unwrap(), transcript);
            assert!(
                lock.is_dir(),
                "failed settlement must leave the refused path untouched"
            );
        }

        #[test]
        fn authoritative_observer_updates_admission_while_the_public_stream_is_pending() {
            struct PendingBill {
                observer: Mutex<Option<UsageObserver>>,
            }

            #[async_trait]
            impl Provider for PendingBill {
                fn name(&self) -> &str {
                    "pending-bill"
                }
                fn api(&self) -> &str {
                    "test"
                }
                fn model_id(&self) -> &str {
                    "observed"
                }
                async fn stream(
                    &self,
                    _context: &Context<'_>,
                    options: &StreamOptions,
                ) -> crate::error::Result<BoxedProviderStream> {
                    *self.observer.lock().unwrap() = options.usage_observer.clone();
                    Ok(Box::pin(futures::stream::pending()))
                }
            }

            futures::executor::block_on(async {
                for corrected in [0.0, 0.25] {
                    let budget = crate::cost::CostBudget::new(None, Some(2.0), 0.0).unwrap();
                    let mut sibling = budget.start_attempt().unwrap();
                    sibling.observe(0.5).unwrap();
                    let probe = Arc::new(PendingBill {
                        observer: Mutex::new(None),
                    });
                    let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                    let mut stream = provider
                        .stream(&Context::default(), &StreamOptions::default())
                        .await
                        .unwrap();
                    let observer = probe.observer.lock().unwrap().clone().unwrap();
                    observer.observe(&cost_message(2.0, 0).usage).unwrap();
                    assert_eq!(budget.snapshot().pending, 2.5);
                    assert!(matches!(
                        budget.admit(),
                        Err(crate::error::Error::CostCap { .. })
                    ));

                    observer
                        .observe_authoritative(&mut crate::model::Usage::default())
                        .unwrap();
                    assert_eq!(
                        budget.snapshot().pending,
                        2.5,
                        "unknown pricing is not a refund"
                    );
                    let mut bill = crate::model::Usage {
                        billing: Some(crate::model::BillingUsage::ReportedTotal {
                            total: corrected,
                        }),
                        ..Default::default()
                    };
                    observer.observe_authoritative(&mut bill).unwrap();
                    assert_eq!(bill.cost.total, corrected);
                    assert_eq!(budget.snapshot().pending, corrected + 0.5);
                    assert_eq!(budget.spent(), 0.0);
                    budget.admit().unwrap();
                    let mut cx = TaskContext::from_waker(futures::task::noop_waker_ref());
                    assert!(stream.as_mut().poll_next(&mut cx).is_pending());

                    drop(stream);
                    assert_eq!(budget.spent(), corrected);
                    assert_eq!(budget.snapshot().pending, 0.5);
                    let revision = budget.snapshot().revision;
                    observer.observe(&cost_message(9.0, 0).usage).unwrap();
                    observer.observe_authoritative(&mut bill).unwrap();
                    assert_eq!(budget.snapshot().revision, revision);
                    drop(sibling);
                    assert_eq!(budget.spent(), corrected + 0.5);
                }
            });
        }

        fn assert_closed(probe: &Probe, budget: &crate::cost::CostBudget, cost: f64) {
            assert_eq!(probe.drops.load(Ordering::SeqCst), 1);
            assert!((budget.spent() - cost).abs() < f64::EPSILON);
            assert_eq!(budget.snapshot().pending, 0.0);
            let revision = budget.snapshot().revision;
            let observer = probe.observer.lock().unwrap().clone().unwrap();
            assert!(observer.accounting.lock().unwrap().attempt.is_none());
            observer.observe(&cost_message(99.0, 0).usage).unwrap();
            observer.observe(&cost_message(f64::NAN, 0).usage).unwrap();
            assert_eq!(budget.snapshot().revision, revision);
            assert!((budget.spent() - cost).abs() < f64::EPSILON);
        }

        #[test]
        fn setup_cancellation_and_failure_keep_acknowledged_usage_and_close_observers() {
            for mode in [Mode::SetupPending, Mode::SetupError] {
                let budget = crate::cost::CostBudget::new(None, Some(0.4), 0.0).unwrap();
                let probe = probe(mode);
                let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                let context = Context::default();
                let options = StreamOptions::default();
                let mut setup = Box::pin(provider.stream(&context, &options));
                let mut cx = TaskContext::from_waker(futures::task::noop_waker_ref());
                let result = std::future::Future::poll(setup.as_mut(), &mut cx);
                if matches!(mode, Mode::SetupPending) {
                    assert!(result.is_pending());
                    assert_eq!(budget.snapshot().pending, 0.5);
                    assert_eq!(probe.drops.load(Ordering::SeqCst), 0);
                } else {
                    assert!(matches!(result, Poll::Ready(Err(_))));
                }
                assert!(matches!(
                    budget.admit(),
                    Err(crate::error::Error::CostCap { .. })
                ));
                drop(setup);
                assert_closed(&probe, &budget, 0.75);
                assert!(matches!(
                    budget.admit(),
                    Err(crate::error::Error::CostCap { .. })
                ));
            }
        }

        #[test]
        fn native_compaction_owns_usage_through_response_failure_and_cancellation() {
            for mode in [
                Mode::SetupPending,
                Mode::SetupError,
                Mode::Done,
                Mode::Eof,
                Mode::Invalid,
                Mode::NativeMalformed,
                Mode::NativeZero,
                Mode::NativeTicks,
                Mode::NativeTicksZero,
                Mode::NativeTicksMalformed,
                Mode::NativeUnpriced,
            ] {
                let budget = crate::cost::CostBudget::new(None, Some(0.4), 0.0).unwrap();
                let probe = probe(mode);
                let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                let body = serde_json::json!({});
                let options = StreamOptions::default();
                let mut request = Box::pin(provider.compact_native(&body, &options));
                let mut cx = TaskContext::from_waker(futures::task::noop_waker_ref());
                let result = std::future::Future::poll(request.as_mut(), &mut cx);
                match mode {
                    Mode::SetupPending => {
                        assert!(result.is_pending());
                        assert_eq!(budget.snapshot().pending, 0.5);
                        assert_eq!(probe.drops.load(Ordering::SeqCst), 0);
                        assert!(matches!(
                            budget.admit(),
                            Err(crate::error::Error::CostCap { .. })
                        ));
                    }
                    Mode::SetupError => assert!(matches!(result, Poll::Ready(Err(_)))),
                    Mode::Invalid | Mode::NativeMalformed | Mode::NativeTicksMalformed => {
                        assert!(matches!(
                            result,
                            Poll::Ready(Err(crate::error::Error::Session(_)))
                        ));
                    }
                    _ => assert!(matches!(result, Poll::Ready(Ok(_)))),
                }
                drop(request);
                let expected = match mode {
                    Mode::Done | Mode::NativeTicks => 0.25,
                    Mode::NativeZero | Mode::NativeTicksZero => 0.0,
                    Mode::Invalid => 0.5,
                    _ => 0.75,
                };
                assert_closed(&probe, &budget, expected);
                match mode {
                    Mode::Done | Mode::NativeZero | Mode::NativeTicks | Mode::NativeTicksZero => {
                        budget.admit().unwrap();
                    }
                    Mode::Invalid | Mode::NativeMalformed | Mode::NativeTicksMalformed => {
                        assert!(matches!(
                            budget.admit(),
                            Err(crate::error::Error::Session(_))
                        ));
                    }
                    _ => assert!(matches!(
                        budget.admit(),
                        Err(crate::error::Error::CostCap { .. })
                    )),
                }
            }
        }

        #[test]
        fn canceled_native_compaction_persists_its_final_charge_to_the_retired_source() {
            let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .unwrap();
            let directory = tempfile::tempdir().unwrap();
            let owner = crate::agent_cx::AgentCx::for_testing_with_io();
            let budget = crate::cost::CostBudget::new(None, Some(0.5), 0.0).unwrap();
            let mut session =
                crate::session::Session::create_with_dir(Some(directory.path().to_path_buf()));
            budget.checkpoint(&mut session).unwrap();
            runtime.block_on(session.save()).unwrap();
            let path = session.path.clone().unwrap();
            let transcript = std::fs::read(&path).unwrap();
            let probe = probe(Mode::SetupPending);
            let provider = guard_with_cost_budget(probe.clone(), budget.clone());
            let body = serde_json::json!({});
            let options = StreamOptions::default();
            let mut request = Box::pin(provider.compact_native(&body, &options));
            let mut cx = TaskContext::from_waker(futures::task::noop_waker_ref());
            assert!(std::future::Future::poll(request.as_mut(), &mut cx).is_pending());

            // Replacement activates the source's fixed journal while the
            // compact request is still pending. Cancellation then drops the
            // provider, which acknowledges more usage during cleanup.
            budget.retire_session(&session, owner.cx()).unwrap();
            drop(request);
            assert_closed(&probe, &budget, 0.75);
            assert_eq!(std::fs::read(&path).unwrap(), transcript);
            let reopened = runtime
                .block_on(crate::session::Session::open(path.to_str().unwrap()))
                .unwrap();
            let restored = crate::cost::resolve_budget(&reopened, None, None, Some(0.5), None)
                .unwrap()
                .unwrap();
            assert_eq!(restored.spent(), 0.75);
            assert!(matches!(
                restored.admit(),
                Err(crate::error::Error::CostCap { .. })
            ));
            assert_eq!(restored.refresh().unwrap().spent, 0.75);
        }

        #[test]
        fn pending_failure_eof_and_terminal_cleanup_settle_once_after_source_drop() {
            futures::executor::block_on(async {
                for mode in [
                    Mode::Pending,
                    Mode::Error,
                    Mode::Eof,
                    Mode::Done,
                    Mode::Invalid,
                ] {
                    let budget = crate::cost::CostBudget::new(None, Some(1.0), 0.0).unwrap();
                    let probe = probe(mode);
                    let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                    let mut stream = provider
                        .stream(&Context::default(), &StreamOptions::default())
                        .await
                        .unwrap();
                    assert_eq!(budget.snapshot().pending, 0.5);
                    let mut cx = TaskContext::from_waker(futures::task::noop_waker_ref());
                    let result = stream.as_mut().poll_next(&mut cx);
                    if matches!(mode, Mode::Pending) {
                        assert!(result.is_pending());
                        assert_eq!(budget.snapshot().pending, 1.0);
                        assert!(budget.admit().is_err());
                        assert_eq!(probe.drops.load(Ordering::SeqCst), 0);
                    } else {
                        assert_eq!(probe.drops.load(Ordering::SeqCst), 1);
                        match mode {
                            Mode::Done => assert!(matches!(
                                result,
                                Poll::Ready(Some(Ok(StreamEvent::Done { .. })))
                            )),
                            Mode::Eof => assert!(matches!(result, Poll::Ready(None))),
                            _ => assert!(matches!(result, Poll::Ready(Some(Err(_))))),
                        }
                        assert!(matches!(
                            stream.as_mut().poll_next(&mut cx),
                            Poll::Ready(None)
                        ));
                    }
                    drop(stream);
                    let expected = match mode {
                        Mode::Done => 0.25,
                        Mode::Invalid => 1.0,
                        _ => 1.25,
                    };
                    assert_closed(&probe, &budget, expected);
                    match mode {
                        Mode::Done => budget.admit().unwrap(),
                        Mode::Invalid => assert!(matches!(
                            budget.admit(),
                            Err(crate::error::Error::Session(_))
                        )),
                        _ => assert!(matches!(
                            budget.admit(),
                            Err(crate::error::Error::CostCap { .. })
                        )),
                    }
                }
            });
        }
    }

    #[test]
    fn provider_cost_guard_refuses_next_attempt_and_prices_before_publishing() {
        futures::executor::block_on(async {
            let budget = crate::cost::CostBudget::new(Some(1.0), Some(3.0), 0.0).unwrap();
            let probe = spend_probe(
                vec![StreamEvent::Done {
                    reason: crate::model::StopReason::Stop,
                    message: cost_message(0.0, 1_000_000),
                }],
                Some(ModelCost {
                    input: 2.0,
                    output: 0.0,
                    cache_read: 0.0,
                    cache_write: 0.0,
                    audio: None,
                }),
            );
            let provider = guard_with_cost_budget(probe.clone(), budget.clone());
            for expected in [2.0, 4.0] {
                let mut stream = provider
                    .stream(&Context::default(), &StreamOptions::default())
                    .await
                    .unwrap();
                let StreamEvent::Done { message, .. } = stream.next().await.unwrap().unwrap()
                else {
                    panic!("terminal response");
                };
                assert!((message.usage.cost.total - 2.0).abs() < f64::EPSILON);
                assert!((budget.spent() - expected).abs() < f64::EPSILON);
                assert!(stream.next().await.is_none());
            }
            assert!(matches!(
                provider
                    .stream(&Context::default(), &StreamOptions::default())
                    .await,
                Err(crate::error::Error::CostCap { .. })
            ));
            assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
            assert!(budget.take_warning().is_some());
            assert!(budget.take_warning().is_none());
        });
    }

    #[test]
    fn terminal_error_and_duplicate_terminal_charge_known_response_once() {
        futures::executor::block_on(async {
            let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
            let mut failed = cost_message(0.75, 1_000_000);
            failed.stop_reason = crate::model::StopReason::Error;
            let probe = spend_probe(
                vec![
                    StreamEvent::Start {
                        partial: cost_message(0.0, 1_000_000),
                    },
                    StreamEvent::Error {
                        reason: crate::model::StopReason::Error,
                        error: failed.clone(),
                    },
                    StreamEvent::Error {
                        reason: crate::model::StopReason::Error,
                        error: failed,
                    },
                ],
                Some(ModelCost {
                    input: 2.0,
                    output: 0.0,
                    cache_read: 0.0,
                    cache_write: 0.0,
                    audio: None,
                }),
            );
            let provider = guard_with_cost_budget(probe, budget.clone());
            let mut stream = provider
                .stream(&Context::default(), &StreamOptions::default())
                .await
                .unwrap();
            while stream.next().await.is_some() {}
            drop(stream);
            assert!(
                (budget.spent() - 0.75).abs() < f64::EPSILON,
                "provider-reported bill wins over catalog and duplicate terminals"
            );
        });
    }

    #[test]
    fn dropped_and_unterminated_streams_keep_only_reported_partial_usage() {
        futures::executor::block_on(async {
            for drain in [false, true] {
                let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
                let provider = guard_with_cost_budget(
                    spend_probe(
                        vec![
                            StreamEvent::Start {
                                partial: cost_message(0.25, 0),
                            },
                            StreamEvent::TextDelta {
                                content_index: 0,
                                delta: "not a billing estimate".to_string(),
                            },
                        ],
                        None,
                    ),
                    budget.clone(),
                );
                let mut stream = provider
                    .stream(&Context::default(), &StreamOptions::default())
                    .await
                    .unwrap();
                stream.next().await.unwrap().unwrap();
                if drain {
                    while stream.next().await.is_some() {}
                }
                drop(stream);
                assert!((budget.spent() - 0.25).abs() < f64::EPSILON);
            }
        });
    }

    #[test]
    fn sparse_snapshot_usage_is_observed_and_settled_on_interruption_once() {
        futures::executor::block_on(async {
            for drain in [false, true] {
                let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
                let snapshot = StreamEvent::Snapshot {
                    partial: Arc::new(cost_message(0.25, 0)),
                    update: crate::model::StreamUpdate::TextStart { content_index: 0 },
                };
                let provider = guard_with_cost_budget(
                    spend_probe(vec![snapshot.clone(), snapshot], None),
                    budget.clone(),
                );
                let mut stream = provider
                    .stream(&Context::default(), &StreamOptions::default())
                    .await
                    .unwrap();
                for _ in 0..2 {
                    assert!(matches!(
                        stream.next().await.unwrap().unwrap(),
                        StreamEvent::Snapshot { .. }
                    ));
                    assert!((budget.snapshot().pending - 0.25).abs() < f64::EPSILON);
                }
                if drain {
                    assert!(stream.next().await.is_none());
                }
                drop(stream);
                assert!((budget.spent() - 0.25).abs() < f64::EPSILON);
                assert_eq!(budget.snapshot().pending, 0.0);
            }
        });
    }

    #[test]
    fn rebinding_provider_replaces_the_previous_session_budget() {
        futures::executor::block_on(async {
            let old = crate::cost::CostBudget::new(None, Some(1.0), 1.0).unwrap();
            let current = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
            let provider = guard_with_cost_budget(
                spend_probe(
                    vec![StreamEvent::Done {
                        reason: crate::model::StopReason::Stop,
                        message: cost_message(0.5, 0),
                    }],
                    None,
                ),
                old.clone(),
            );
            let provider = guard_with_cost_budget(
                guard_with_cost_budget(provider, current.clone()),
                current.clone(),
            );
            let mut stream = provider
                .stream(&Context::default(), &StreamOptions::default())
                .await
                .unwrap();
            stream.next().await.unwrap().unwrap();
            drop(stream);
            assert!((old.spent() - 1.0).abs() < f64::EPSILON);
            assert!((current.spent() - 0.5).abs() < f64::EPSILON);
        });
    }

    #[test]
    fn invalid_reported_cost_cannot_be_hidden_by_catalog_pricing() {
        futures::executor::block_on(async {
            for reported in [-1.0, f64::NAN, f64::INFINITY] {
                for partial in [false, true] {
                    let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
                    let mut events = Vec::new();
                    if partial {
                        events.push(StreamEvent::Start {
                            partial: cost_message(reported, 1_000_000),
                        });
                    }
                    events.push(StreamEvent::Done {
                        reason: crate::model::StopReason::Stop,
                        message: cost_message(if partial { 0.5 } else { reported }, 1_000_000),
                    });
                    let probe = spend_probe(
                        events,
                        Some(ModelCost {
                            input: 2.0,
                            output: 0.0,
                            cache_read: 0.0,
                            cache_write: 0.0,
                            audio: None,
                        }),
                    );
                    let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                    let mut stream = provider
                        .stream(&Context::default(), &StreamOptions::default())
                        .await
                        .unwrap();
                    while stream.next().await.is_some() {}
                    drop(stream);
                    assert!(matches!(
                        provider
                            .stream(&Context::default(), &StreamOptions::default())
                            .await,
                        Err(crate::error::Error::Session(_))
                    ));
                    assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
                    assert_eq!(
                        budget.spent(),
                        0.0,
                        "invalid usage was not repriced as valid spend"
                    );
                }
            }
        });
    }

    #[test]
    fn reported_bills_validate_ticks_usd_and_conflicting_representations() {
        for (wire, expected) in [
            (serde_json::json!({}), None),
            (serde_json::json!({"cost": 0.25}), Some(0.25)),
            (serde_json::json!({"cost_in_usd_ticks": 0}), Some(0.0)),
            (
                serde_json::json!({"cost_in_usd_ticks": 2_500_000_000_u64}),
                Some(0.25),
            ),
            (
                serde_json::json!({"cost": 0.25, "cost_in_usd_ticks": 2_500_000_000_u64}),
                Some(0.25),
            ),
        ] {
            assert_eq!(
                reported_cost_total(wire.get("cost"), wire.get("cost_in_usd_ticks")).unwrap(),
                expected,
                "{wire}"
            );
        }
        // Adjacent floating-point representations are harmless; a missing
        // whole tick is a conflicting bill even at sub-cent prices.
        let adjacent = f64::from_bits(0.04_f64.to_bits() + 1);
        assert_eq!(
            reported_cost_total(
                Some(&serde_json::json!(adjacent)),
                Some(&serde_json::json!(400_000_000))
            )
            .unwrap(),
            Some(0.04)
        );
        for wire in [
            serde_json::json!({"cost_in_usd_ticks": null}),
            serde_json::json!({"cost_in_usd_ticks": -1}),
            serde_json::json!({"cost_in_usd_ticks": 1.5}),
            serde_json::json!({"cost_in_usd_ticks": 0.0}),
            serde_json::json!({"cost_in_usd_ticks": "400000000"}),
            serde_json::json!({"cost_in_usd_ticks": {"total": 400_000_000}}),
            serde_json::json!({"cost": 0, "cost_in_usd_ticks": 1}),
            serde_json::json!({"cost": 0.04, "cost_in_usd_ticks": 400_000_001}),
            serde_json::json!({"cost": 0.03, "cost_in_usd_ticks": 400_000_000}),
            serde_json::json!({"cost": null, "cost_in_usd_ticks": 0}),
            serde_json::json!({"cost": "0", "cost_in_usd_ticks": 0}),
            serde_json::json!({"cost": -1, "cost_in_usd_ticks": 0}),
            serde_json::json!({"cost": 0, "cost_in_usd_ticks": null}),
        ] {
            assert!(
                reported_cost_total(wire.get("cost"), wire.get("cost_in_usd_ticks")).is_err(),
                "invalid billing was accepted: {wire}"
            );
        }
    }

    #[test]
    fn native_compaction_tick_bills_cover_tools_and_override_catalog_estimates() {
        futures::executor::block_on(async {
            for priced in [false, true] {
                for (ticks, expected) in [(0_u64, 0.0), (2_500_000_000_u64, 0.25)] {
                    let budget = crate::cost::CostBudget::new(None, Some(0.2), 0.0).unwrap();
                    let mut probe = spend_probe(
                        vec![],
                        priced.then_some(ModelCost {
                            input: 1_000_000.0,
                            output: 1_000_000.0,
                            ..Default::default()
                        }),
                    );
                    let response = serde_json::json!({"usage": {
                        "input_tokens": 10, "output_tokens": 1,
                        "cost_in_usd_ticks": ticks
                    }});
                    Arc::get_mut(&mut probe).unwrap().native_response = Some(response.clone());
                    let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                    let actual = provider
                        .compact_native(&serde_json::json!({}), &StreamOptions::default())
                        .await
                        .unwrap();
                    assert_eq!(actual, response);
                    assert_eq!(budget.spent(), expected);
                    assert_eq!(budget.snapshot().pending, 0.0);
                    if ticks == 0 {
                        budget.admit().unwrap();
                    } else {
                        assert!(matches!(
                            provider
                                .stream(&Context::default(), &StreamOptions::default())
                                .await,
                            Err(crate::error::Error::CostCap { .. })
                        ));
                    }
                    assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
                }
            }
        });
    }

    #[test]
    fn native_compaction_quarantines_invalid_reported_cost_before_pricing() {
        futures::executor::block_on(async {
            for usage in [
                serde_json::json!({"cost": -1.0}),
                serde_json::json!({"cost": "invalid"}),
                serde_json::json!({"cost_in_usd_ticks": null}),
                serde_json::json!({"cost_in_usd_ticks": -1}),
                serde_json::json!({"cost_in_usd_ticks": 0.5}),
                serde_json::json!({"cost_in_usd_ticks": "0"}),
                serde_json::json!({"cost": 0, "cost_in_usd_ticks": 1}),
                serde_json::json!({"cost": null, "cost_in_usd_ticks": 0}),
                serde_json::json!({"cost": 0, "cost_in_usd_ticks": null}),
            ] {
                let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
                let mut probe = spend_probe(
                    vec![],
                    Some(ModelCost {
                        input: 2.0,
                        output: 4.0,
                        cache_read: 1.0,
                        cache_write: 0.0,
                        audio: None,
                    }),
                );
                Arc::get_mut(&mut probe).unwrap().native_response =
                    Some(serde_json::json!({"usage": usage}));
                let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                provider
                    .compact_native(&serde_json::json!({}), &StreamOptions::default())
                    .await
                    .expect_err("invalid billing must surface on the request which reported it");
                assert!(matches!(
                    provider
                        .compact_native(&serde_json::json!({}), &StreamOptions::default())
                        .await,
                    Err(crate::error::Error::Session(_))
                ));
                assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
                assert_eq!(budget.spent(), 0.0);
            }
        });
    }

    #[test]
    fn native_compaction_rejects_malformed_or_inconsistent_token_billing_before_readmission() {
        futures::executor::block_on(async {
            let invalid = [
                serde_json::Value::Null,
                serde_json::json!([]),
                serde_json::json!({}),
                serde_json::json!({"input_tokens": -1, "output_tokens": 0}),
                serde_json::json!({"input_tokens": 100, "output_tokens": "2"}),
                serde_json::json!({"input_tokens": 100, "output_tokens": 0.5}),
                serde_json::json!({"input_tokens": 100}),
                serde_json::json!({"input_tokens": u64::MAX, "output_tokens": 1}),
                serde_json::json!({"input_tokens": 100, "output_tokens": 2, "total_tokens": 100}),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 101}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cached_tokens": "90"}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cached_tokens": null}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 41}
                }),
                serde_json::json!({
                    "input_tokens": u64::MAX, "output_tokens": 0,
                    "input_tokens_details": {"cached_tokens": u64::MAX, "cache_write_tokens": 1}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cache_write_tokens": -1}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cache_write_tokens": null}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cache_write_tokens": 30,
                        "cache_write_tokens_details": {"ttl_30m_tokens": 29, "ttl_12h_tokens": 0}}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cache_write_tokens": 30,
                        "cache_write_tokens_details": {"ttl_30m_tokens": 20, "ttl_12h_tokens": 10}}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"cache_write_tokens": 30,
                        "cache_write_tokens_details": {"ttl_30m_tokens": 30}}
                }),
                serde_json::json!({
                    "input_tokens": u64::MAX, "output_tokens": 0,
                    "input_tokens_details": {"cache_write_tokens": u64::MAX,
                        "cache_write_tokens_details": {"ttl_30m_tokens": u64::MAX, "ttl_12h_tokens": 1}}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "input_tokens_details": {"audio_tokens": 10}
                }),
                serde_json::json!({
                    "input_tokens": 100, "output_tokens": 2,
                    "output_tokens_details": {"audio_tokens": 1}
                }),
            ];
            for usage in invalid {
                let budget = crate::cost::CostBudget::new(None, Some(5.0), 0.0).unwrap();
                let mut probe = spend_probe(
                    vec![],
                    Some(ModelCost {
                        input: 2.0,
                        output: 4.0,
                        cache_read: 1.0,
                        ..Default::default()
                    }),
                );
                Arc::get_mut(&mut probe).unwrap().native_response =
                    Some(serde_json::json!({"usage": usage}));
                let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                let result = provider
                    .compact_native(&serde_json::json!({}), &StreamOptions::default())
                    .await;
                assert!(matches!(result, Err(crate::error::Error::Session(_))));
                assert_eq!(budget.snapshot().pending, 0.0);
                assert_eq!(
                    budget.spent(),
                    0.0,
                    "invalid evidence does not invent a bill"
                );
                assert!(matches!(
                    provider
                        .stream(&Context::default(), &StreamOptions::default())
                        .await,
                    Err(crate::error::Error::Session(_))
                ));
                assert!(matches!(
                    provider
                        .compact_native(&serde_json::json!({}), &StreamOptions::default())
                        .await,
                    Err(crate::error::Error::Session(_))
                ));
                assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn native_compaction_billed_total_does_not_require_a_token_partition() {
        futures::executor::block_on(async {
            for (total, long_retention) in [(0.0, false), (0.5, false), (0.0, true), (0.5, true)] {
                let budget = crate::cost::CostBudget::new(None, Some(0.25), 0.0).unwrap();
                let mut probe = spend_probe(vec![], Some(ModelCost::default()));
                let mut response = serde_json::json!({
                    "output": [{"type": "compaction", "encrypted_content": "retained"}],
                    "usage": {
                        "input_tokens": "unknown",
                        "input_tokens_details": {"audio_tokens": 100},
                        "cost": total
                    }
                });
                if long_retention {
                    response["usage"] = serde_json::json!({
                        "input_tokens": 100,
                        "output_tokens": 2,
                        "input_tokens_details": {"cache_write_tokens": 30,
                            "cache_write_tokens_details": {"ttl_30m_tokens": 20, "ttl_12h_tokens": 10}},
                        "cost": total
                    });
                }
                Arc::get_mut(&mut probe).unwrap().native_response = Some(response.clone());
                let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                let actual = provider
                    .compact_native(&serde_json::json!({}), &StreamOptions::default())
                    .await
                    .unwrap();
                assert_eq!(actual, response, "native replay payload is unchanged");
                assert!((budget.spent() - total).abs() < f64::EPSILON);
                assert_eq!(budget.snapshot().pending, 0.0);
                if total == 0.0 {
                    budget.admit().unwrap();
                } else {
                    assert!(matches!(
                        budget.admit(),
                        Err(crate::error::Error::CostCap { .. })
                    ));
                }
                assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn native_compaction_shares_admission_and_cache_aware_accounting() {
        futures::executor::block_on(async {
            let budget = crate::cost::CostBudget::new(None, Some(3.0), 0.0).unwrap();
            let probe = spend_probe(
                vec![],
                Some(ModelCost {
                    input: 2.0,
                    output: 4.0,
                    cache_read: 1.0,
                    cache_write: 0.0,
                    audio: None,
                }),
            );
            let provider = guard_with_cost_budget(probe.clone(), budget.clone());
            let body = serde_json::json!({});
            provider
                .compact_native(&body, &StreamOptions::default())
                .await
                .unwrap();
            assert!((budget.spent() - 3.75).abs() < f64::EPSILON);
            assert!(matches!(
                provider
                    .compact_native(&body, &StreamOptions::default())
                    .await,
                Err(crate::error::Error::CostCap { .. })
            ));
            assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        });
    }

    #[test]
    fn native_compaction_prices_exclusive_input_and_cache_write_buckets() {
        futures::executor::block_on(async {
            for include_lifetime in [false, true] {
                let mut details = serde_json::json!({
                    "cached_tokens": 60,
                    "cache_write_tokens": 30
                });
                if include_lifetime {
                    details["cache_write_tokens_details"] = serde_json::json!({
                        "ttl_30m_tokens": 30,
                        "ttl_12h_tokens": 0
                    });
                }
                let response = serde_json::json!({"usage": {
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "total_tokens": 110,
                    "input_tokens_details": details
                }});
                let budget = crate::cost::CostBudget::new(None, Some(205.0), 0.0).unwrap();
                let mut probe = spend_probe(
                    vec![],
                    Some(ModelCost {
                        input: 2_000_000.0,
                        output: 4_000_000.0,
                        cache_read: 1_000_000.0,
                        cache_write: 3_000_000.0,
                        audio: None,
                    }),
                );
                Arc::get_mut(&mut probe).unwrap().native_response = Some(response.clone());
                let provider = guard_with_cost_budget(probe.clone(), budget.clone());
                let actual = provider
                    .compact_native(&serde_json::json!({}), &StreamOptions::default())
                    .await
                    .unwrap();
                assert_eq!(actual, response, "native replay payload is unchanged");
                // 10 ordinary inputs, 10 outputs, 60 reads, and 30 writes.
                assert_eq!(budget.spent(), 210.0);
                assert_eq!(budget.snapshot().pending, 0.0);
                assert!(matches!(
                    provider
                        .stream(&Context::default(), &StreamOptions::default())
                        .await,
                    Err(crate::error::Error::CostCap { .. })
                ));
                assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            }
        });
    }

    #[test]
    fn native_compaction_preserves_an_explicit_zero_bill() {
        futures::executor::block_on(async {
            let budget = crate::cost::CostBudget::new(None, Some(0.1), 0.0).unwrap();
            let mut probe = spend_probe(
                vec![],
                Some(ModelCost {
                    input: 2.0,
                    output: 4.0,
                    cache_read: 1.0,
                    ..Default::default()
                }),
            );
            Arc::get_mut(&mut probe).unwrap().native_cost = Some(serde_json::json!(0));
            let provider = guard_with_cost_budget(probe.clone(), budget.clone());
            provider
                .compact_native(&serde_json::json!({}), &StreamOptions::default())
                .await
                .unwrap();
            assert_eq!(budget.spent(), 0.0);
            budget.admit().unwrap();
            assert_eq!(probe.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        });
    }

    // ========================================================================
    // Api enum: FromStr + Display round-trips
    // ========================================================================

    #[test]
    fn api_from_str_known_variants() {
        let cases = [
            ("anthropic-messages", Api::AnthropicMessages),
            ("openai-completions", Api::OpenAICompletions),
            ("openai-responses", Api::OpenAIResponses),
            ("openai-codex-responses", Api::OpenAICodexResponses),
            ("azure-openai-responses", Api::AzureOpenAIResponses),
            ("bedrock-converse-stream", Api::BedrockConverseStream),
            ("google-generative-ai", Api::GoogleGenerativeAI),
            ("google-gemini-cli", Api::GoogleGeminiCli),
            ("google-vertex", Api::GoogleVertex),
        ];
        for (input, expected) in &cases {
            let parsed: Api = input.parse().unwrap();
            assert_eq!(&parsed, expected, "from_str({input})");
        }
    }

    #[test]
    fn api_display_known_variants() {
        let cases = [
            (Api::AnthropicMessages, "anthropic-messages"),
            (Api::OpenAICompletions, "openai-completions"),
            (Api::OpenAIResponses, "openai-responses"),
            (Api::OpenAICodexResponses, "openai-codex-responses"),
            (Api::AzureOpenAIResponses, "azure-openai-responses"),
            (Api::BedrockConverseStream, "bedrock-converse-stream"),
            (Api::GoogleGenerativeAI, "google-generative-ai"),
            (Api::GoogleGeminiCli, "google-gemini-cli"),
            (Api::GoogleVertex, "google-vertex"),
        ];
        for (variant, expected) in &cases {
            assert_eq!(&variant.to_string(), expected, "display for {variant:?}");
        }
    }

    #[test]
    fn api_round_trip_all_known() {
        let variants = [
            Api::AnthropicMessages,
            Api::OpenAICompletions,
            Api::OpenAIResponses,
            Api::OpenAICodexResponses,
            Api::AzureOpenAIResponses,
            Api::BedrockConverseStream,
            Api::GoogleGenerativeAI,
            Api::GoogleGeminiCli,
            Api::GoogleVertex,
        ];
        for variant in &variants {
            let s = variant.to_string();
            let parsed: Api = s.parse().unwrap();
            assert_eq!(&parsed, variant, "round-trip failed for {variant:?} -> {s}");
        }
    }

    #[test]
    fn api_custom_variant() {
        let parsed: Api = "my-custom-api".parse().unwrap();
        assert_eq!(parsed, Api::Custom("my-custom-api".to_string()));
        assert_eq!(parsed.to_string(), "my-custom-api");
    }

    #[test]
    fn api_empty_string_rejected() {
        let result: Result<Api, _> = "".parse();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "API identifier cannot be empty");
    }

    // ========================================================================
    // KnownProvider enum: FromStr + Display round-trips
    // ========================================================================

    #[test]
    fn provider_from_str_known_variants() {
        let cases = [
            ("anthropic", KnownProvider::Anthropic),
            ("openai", KnownProvider::OpenAI),
            ("google", KnownProvider::Google),
            ("google-vertex", KnownProvider::GoogleVertex),
            ("amazon-bedrock", KnownProvider::AmazonBedrock),
            ("azure-openai", KnownProvider::AzureOpenAI),
            ("azure", KnownProvider::AzureOpenAI),
            ("azure-cognitive-services", KnownProvider::AzureOpenAI),
            ("github-copilot", KnownProvider::GithubCopilot),
            ("xai", KnownProvider::XAI),
            ("groq", KnownProvider::Groq),
            ("cerebras", KnownProvider::Cerebras),
            ("openrouter", KnownProvider::OpenRouter),
            ("mistral", KnownProvider::Mistral),
        ];
        for (input, expected) in &cases {
            let parsed: KnownProvider = input.parse().unwrap();
            assert_eq!(&parsed, expected, "from_str({input})");
        }
    }

    #[test]
    fn provider_display_known_variants() {
        let cases = [
            (KnownProvider::Anthropic, "anthropic"),
            (KnownProvider::OpenAI, "openai"),
            (KnownProvider::Google, "google"),
            (KnownProvider::GoogleVertex, "google-vertex"),
            (KnownProvider::AmazonBedrock, "amazon-bedrock"),
            (KnownProvider::AzureOpenAI, "azure-openai"),
            (KnownProvider::GithubCopilot, "github-copilot"),
            (KnownProvider::XAI, "xai"),
            (KnownProvider::Groq, "groq"),
            (KnownProvider::Cerebras, "cerebras"),
            (KnownProvider::OpenRouter, "openrouter"),
            (KnownProvider::Mistral, "mistral"),
        ];
        for (variant, expected) in &cases {
            assert_eq!(&variant.to_string(), expected, "display for {variant:?}");
        }
    }

    #[test]
    fn provider_round_trip_all_known() {
        let variants = [
            KnownProvider::Anthropic,
            KnownProvider::OpenAI,
            KnownProvider::Google,
            KnownProvider::GoogleVertex,
            KnownProvider::AmazonBedrock,
            KnownProvider::AzureOpenAI,
            KnownProvider::GithubCopilot,
            KnownProvider::XAI,
            KnownProvider::Groq,
            KnownProvider::Cerebras,
            KnownProvider::OpenRouter,
            KnownProvider::Mistral,
        ];
        for variant in &variants {
            let s = variant.to_string();
            let parsed: KnownProvider = s.parse().unwrap();
            assert_eq!(&parsed, variant, "round-trip failed for {variant:?} -> {s}");
        }
    }

    #[test]
    fn provider_custom_variant() {
        let parsed: KnownProvider = "my-custom-provider".parse().unwrap();
        assert_eq!(
            parsed,
            KnownProvider::Custom("my-custom-provider".to_string())
        );
        assert_eq!(parsed.to_string(), "my-custom-provider");
    }

    #[test]
    fn provider_empty_string_rejected() {
        let result: Result<KnownProvider, _> = "".parse();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "Provider identifier cannot be empty");
    }

    // ========================================================================
    // Model::calculate_cost
    // ========================================================================

    fn test_model() -> Model {
        Model {
            id: "test-model".to_string(),
            name: "Test Model".to_string(),
            api: "anthropic-messages".to_string(),
            provider: "anthropic".to_string(),
            base_url: "https://api.anthropic.com".to_string(),
            reasoning: false,
            input: vec![InputType::Text],
            cost: ModelCost {
                input: 3.0,   // $3 per million input tokens
                output: 15.0, // $15 per million output tokens
                cache_read: 0.3,
                cache_write: 3.75,
                audio: None,
            },
            context_window: 200_000,
            max_tokens: 8192,
            headers: HashMap::new(),
        }
    }

    /// gh #214: a distinct name leads the label and the identity follows; a
    /// name that is empty or just repeats the id adds nothing.
    #[test]
    fn display_label_shows_a_distinct_name_and_keeps_the_identity() {
        let mut model = test_model();
        assert_eq!(model.display_label(), "anthropic/test-model (Test Model)");
        model.name = "test-model".to_string();
        assert_eq!(model.display_label(), "anthropic/test-model");
        model.name = "  ".to_string();
        assert_eq!(model.display_label(), "anthropic/test-model");
        model.name = "anthropic/test-model".to_string();
        assert_eq!(model.display_label(), "anthropic/test-model");
    }

    /// gh #214 under the OMP rule: the name wins, the id is the fallback, and
    /// only a leading "Claude " is trimmed.
    #[test]
    fn status_label_prefers_the_name_like_omp() {
        let mut model = test_model();
        assert_eq!(model.status_label(), "Test Model");
        model.name = "Claude Opus 4.6".to_string();
        assert_eq!(model.status_label(), "Opus 4.6");
        model.name = "Not Claude Opus".to_string();
        assert_eq!(model.status_label(), "Not Claude Opus");
        model.name = "  ".to_string();
        assert_eq!(model.status_label(), "test-model");
    }

    /// gh #221: usage pricing fills every cost component from catalog rates.
    #[test]
    fn price_usage_fills_components_and_total_from_catalog_rates() {
        let model = test_model();
        let mut usage = crate::model::Usage {
            input: 1000,
            output: 500,
            cache_read: 2000,
            cache_write: 1000,
            total_tokens: 4500,
            cost: crate::model::Cost::default(),
            billing: None,
        };
        model.cost.price_usage(&mut usage).unwrap();
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        assert!(close(usage.cost.input, 0.003));
        assert!(close(usage.cost.output, 0.0075));
        assert!(close(usage.cost.cache_read, 0.0006));
        assert!(close(usage.cost.cache_write, 0.00375));
        assert!(close(
            usage.cost.total,
            model.calculate_cost(1000, 500, 2000, 1000)
        ));
        assert!(model.cost.is_priced());
        assert!(
            !ModelCost {
                input: 0.0,
                output: 0.0,
                cache_read: 0.0,
                cache_write: 0.0,
                audio: None,
            }
            .is_priced()
        );
    }

    /// gh #221: a provider-reported total (OpenRouter `usage.cost`) is the
    /// billed amount and wins over the catalog sum; components still come
    /// from the catalog so the breakdown stays available.
    #[test]
    fn price_usage_keeps_provider_reported_total() {
        let model = test_model();
        let mut usage = crate::model::Usage {
            input: 1000,
            output: 500,
            cache_read: 0,
            cache_write: 0,
            total_tokens: 1500,
            billing: None,
            cost: crate::model::Cost {
                total: 0.0421,
                ..crate::model::Cost::default()
            },
        };
        model.cost.price_usage(&mut usage).unwrap();
        assert!((usage.cost.total - 0.0421).abs() < 1e-12);
        assert!((usage.cost.input - 0.003).abs() < 1e-12);
        assert!((usage.cost.output - 0.0075).abs() < 1e-12);
    }

    #[test]
    fn audio_pricing_uses_exclusive_billing_buckets_without_changing_context_counts() {
        use crate::model::{BillingTokenCounts, BillingUsage, Usage};

        let rates = ModelCost {
            input: 2.5,
            output: 10.0,
            cache_read: 0.5,
            cache_write: 1.0,
            audio: Some(AudioModelCost {
                input: Some(32.0),
                output: Some(64.0),
                cache_read: Some(4.0),
                cache_write: Some(8.0),
            }),
        };
        let mut usage = Usage {
            input: 10_000,
            output: 500,
            cache_read: 20,
            total_tokens: 10_520,
            billing: Some(BillingUsage::Tokens {
                text: BillingTokenCounts {
                    input: 10,
                    output: 3,
                    cache_read: 2,
                    cache_write: 1,
                },
                audio: BillingTokenCounts {
                    input: 1000,
                    output: 5,
                    cache_read: 6,
                    cache_write: 7,
                },
                reported_total: None,
            }),
            ..Default::default()
        };
        rates.price_usage(&mut usage).unwrap();
        assert!((usage.cost.input - 0.032_025).abs() < 1e-12);
        assert!((usage.cost.output - 0.000_35).abs() < 1e-12);
        assert!((usage.cost.cache_read - 0.000_025).abs() < 1e-12);
        assert!((usage.cost.cache_write - 0.000_057).abs() < 1e-12);
        assert!((usage.cost.total - 0.032_457).abs() < 1e-12);
        let first = serde_json::to_value(&usage).unwrap();
        rates.price_usage(&mut usage).unwrap();
        assert_eq!(serde_json::to_value(&usage).unwrap(), first);
        assert_eq!(
            (
                usage.input,
                usage.output,
                usage.cache_read,
                usage.total_tokens
            ),
            (10_000, 500, 20, 10_520)
        );
    }

    #[test]
    fn audio_pricing_distinguishes_unknown_rates_from_explicit_free_buckets() {
        use crate::model::{BillingTokenCounts, BillingUsage, Usage};

        let fresh_usage = || Usage {
            billing: Some(BillingUsage::Tokens {
                text: BillingTokenCounts::default(),
                audio: BillingTokenCounts {
                    input: 1000,
                    ..Default::default()
                },
                reported_total: None,
            }),
            ..Default::default()
        };
        let mut unknown = fresh_usage();
        assert!(ModelCost::default().price_usage(&mut unknown).is_err());
        assert!(matches!(
            unknown.billing,
            Some(BillingUsage::Unavailable { .. })
        ));
        assert_eq!(unknown.cost.total, 0.0);
        assert!(!serde_json::to_string(&unknown).unwrap().contains("NaN"));

        let free = ModelCost {
            audio: Some(AudioModelCost {
                input: Some(0.0),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            free.is_priced(),
            "explicitly free audio metadata reaches the provider"
        );
        let mut usage = fresh_usage();
        free.price_usage(&mut usage).unwrap();
        assert_eq!(usage.cost.total, 0.0);
        assert!(usage.has_explicit_billing());
        assert!(
            serde_json::to_value(ModelCost::default())
                .unwrap()
                .get("audio")
                .is_none()
        );
        let restored: ModelCost =
            serde_json::from_value(serde_json::to_value(&free).unwrap()).unwrap();
        assert_eq!(restored.audio.as_ref().unwrap().input, Some(0.0));
        assert_eq!(restored.audio.as_ref().unwrap().cache_read, None);

        usage.billing = Some(BillingUsage::Tokens {
            text: BillingTokenCounts::default(),
            audio: BillingTokenCounts {
                cache_read: 1,
                ..Default::default()
            },
            reported_total: None,
        });
        assert!(
            free.price_usage(&mut usage).is_err(),
            "unknown audio cache is not silently free"
        );
    }

    #[test]
    fn authoritative_billing_overrides_missing_rates_and_prior_estimates() {
        use crate::model::{BillingTokenCounts, BillingUsage, Usage};

        let mut usage = Usage {
            input: 999,
            billing: Some(BillingUsage::Tokens {
                text: BillingTokenCounts::default(),
                audio: BillingTokenCounts {
                    input: 1000,
                    ..Default::default()
                },
                reported_total: Some(0.0),
            }),
            ..Default::default()
        };
        usage.cost.total = 3.0;
        ModelCost::default().price_usage(&mut usage).unwrap();
        assert_eq!(usage.cost.total, 0.0);
        ModelCost::default().price_usage(&mut usage).unwrap();
        assert_eq!(usage.cost.total, 0.0);
        usage.billing = Some(BillingUsage::ReportedTotal { total: 0.25 });
        ModelCost::default().price_usage(&mut usage).unwrap();
        assert_eq!(usage.cost.total, 0.25);
        assert_eq!(usage.input, 999);
        usage.billing = Some(BillingUsage::ReportedTotal { total: -1.0 });
        assert!(ModelCost::default().price_usage(&mut usage).is_err());
        assert!(matches!(
            usage.billing,
            Some(BillingUsage::Unavailable { .. })
        ));
        assert!(usage.cost.total.is_finite());
    }

    #[test]
    fn calculate_cost_basic() {
        let model = test_model();
        // 1000 input tokens at $3/M = $0.003
        // 500 output tokens at $15/M = $0.0075
        let cost = model.calculate_cost(1000, 500, 0, 0);
        let input_expected = (3.0 / 1_000_000.0) * 1000.0;
        let output_expected = (15.0 / 1_000_000.0) * 500.0;
        let expected = input_expected + output_expected;
        assert!(
            (cost - expected).abs() < f64::EPSILON,
            "expected {expected}, got {cost}"
        );
    }

    #[test]
    fn calculate_cost_with_cache() {
        let model = test_model();
        let cost = model.calculate_cost(1000, 500, 2000, 1000);
        let input_expected = (3.0 / 1_000_000.0) * 1000.0;
        let output_expected = (15.0 / 1_000_000.0) * 500.0;
        let cache_read_expected = (0.3 / 1_000_000.0) * 2000.0;
        let cache_write_expected = (3.75 / 1_000_000.0) * 1000.0;
        let expected =
            input_expected + output_expected + cache_read_expected + cache_write_expected;
        assert!(
            (cost - expected).abs() < 1e-12,
            "expected {expected}, got {cost}"
        );
    }

    #[test]
    fn calculate_cost_zero_tokens() {
        let model = test_model();
        let cost = model.calculate_cost(0, 0, 0, 0);
        assert!((cost).abs() < f64::EPSILON, "zero tokens should cost $0");
    }

    #[test]
    fn calculate_cost_large_token_count() {
        let model = test_model();
        // 1 million tokens each
        let cost = model.calculate_cost(1_000_000, 1_000_000, 0, 0);
        let expected = 3.0 + 15.0; // $3 input + $15 output
        assert!(
            (cost - expected).abs() < 1e-10,
            "expected {expected}, got {cost}"
        );
    }

    // ========================================================================
    // Default values
    // ========================================================================

    #[test]
    fn thinking_budgets_default() {
        let budgets = ThinkingBudgets::default();
        assert_eq!(budgets.minimal, 1024);
        assert_eq!(budgets.low, 2048);
        assert_eq!(budgets.medium, 8192);
        assert_eq!(budgets.high, 16384);
        assert_eq!(budgets.xhigh, 32768);
    }

    #[test]
    fn cache_retention_default_is_none() {
        assert_eq!(CacheRetention::default(), CacheRetention::None);
    }

    #[test]
    fn stream_options_default() {
        let opts = StreamOptions::default();
        assert!(opts.temperature.is_none());
        assert!(opts.max_tokens.is_none());
        assert!(opts.api_key.is_none());
        assert_eq!(opts.cache_retention, CacheRetention::None);
        assert!(opts.session_id.is_none());
        assert!(opts.headers.is_empty());
        assert!(opts.thinking_level.is_none());
        assert!(opts.thinking_budgets.is_none());
    }

    #[test]
    fn context_default() {
        let ctx = Context::default();
        assert!(ctx.system_prompt.is_none());
        assert!(ctx.messages.is_empty());
        assert!(ctx.tools.is_empty());
    }

    // ========================================================================
    // InputType serde
    // ========================================================================

    #[test]
    fn input_type_serialization() {
        let text_json = serde_json::to_string(&InputType::Text).unwrap();
        assert_eq!(text_json, "\"text\"");

        let image_json = serde_json::to_string(&InputType::Image).unwrap();
        assert_eq!(image_json, "\"image\"");

        let text: InputType = serde_json::from_str("\"text\"").unwrap();
        assert_eq!(text, InputType::Text);

        let image: InputType = serde_json::from_str("\"image\"").unwrap();
        assert_eq!(image, InputType::Image);
    }

    #[test]
    fn input_type_video_audio_serde_and_parse() {
        assert_eq!(
            serde_json::to_string(&InputType::Video).unwrap(),
            "\"video\""
        );
        assert_eq!(
            serde_json::to_string(&InputType::Audio).unwrap(),
            "\"audio\""
        );
        let video: InputType = serde_json::from_str("\"video\"").unwrap();
        assert_eq!(video, InputType::Video);
        for kind in [
            InputType::Text,
            InputType::Image,
            InputType::Video,
            InputType::Audio,
        ] {
            assert_eq!(InputType::parse(kind.as_str()), Some(kind));
        }
        assert_eq!(InputType::parse(" AUDIO "), Some(InputType::Audio));
        assert_eq!(InputType::parse("hologram"), None);
    }

    // ========================================================================
    // ModelCost serde
    // ========================================================================

    #[test]
    fn model_cost_camel_case_serialization() {
        let cost = ModelCost {
            input: 3.0,
            output: 15.0,
            cache_read: 0.3,
            cache_write: 3.75,
            audio: None,
        };
        let json = serde_json::to_string(&cost).unwrap();
        assert!(
            json.contains("\"cacheRead\""),
            "should use camelCase: {json}"
        );
        assert!(
            json.contains("\"cacheWrite\""),
            "should use camelCase: {json}"
        );

        let parsed: ModelCost = serde_json::from_str(&json).unwrap();
        assert!((parsed.input - 3.0).abs() < f64::EPSILON);
        assert!((parsed.cache_read - 0.3).abs() < f64::EPSILON);
    }

    mod proptests {
        use super::*;
        use proptest::prelude::*;

        fn arb_model(rate: f64) -> Model {
            Model {
                id: "m".to_string(),
                name: "m".to_string(),
                api: "anthropic-messages".to_string(),
                provider: "test".to_string(),
                base_url: String::new(),
                reasoning: false,
                input: vec![InputType::Text],
                cost: ModelCost {
                    input: rate,
                    output: rate,
                    cache_read: rate,
                    cache_write: rate,
                    audio: None,
                },
                context_window: 128_000,
                max_tokens: 8192,
                headers: HashMap::new(),
            }
        }

        // ====================================================================
        // calculate_cost
        // ====================================================================

        proptest! {
            #[test]
            fn cost_zero_tokens_is_zero(rate in 0.0f64..1000.0) {
                let m = arb_model(rate);
                let cost = m.calculate_cost(0, 0, 0, 0);
                assert!((cost).abs() < f64::EPSILON);
            }

            #[test]
            fn cost_non_negative(
                rate in 0.0f64..100.0,
                input in 0u64..10_000_000,
                output in 0u64..10_000_000,
                cr in 0u64..10_000_000,
                cw in 0u64..10_000_000,
            ) {
                let m = arb_model(rate);
                assert!(m.calculate_cost(input, output, cr, cw) >= 0.0);
            }

            #[test]
            fn cost_linearity(
                rate in 0.001f64..50.0,
                tokens in 1u64..1_000_000,
            ) {
                let m = arb_model(rate);
                let single = m.calculate_cost(tokens, 0, 0, 0);
                let double = m.calculate_cost(tokens * 2, 0, 0, 0);
                assert!((double - single * 2.0).abs() < 1e-6,
                    "doubling tokens should double cost: single={single}, double={double}");
            }

            #[test]
            fn cost_additivity(
                rate in 0.001f64..50.0,
                input in 0u64..1_000_000,
                output in 0u64..1_000_000,
            ) {
                let m = arb_model(rate);
                let combined = m.calculate_cost(input, output, 0, 0);
                let separate = m.calculate_cost(input, 0, 0, 0)
                    + m.calculate_cost(0, output, 0, 0);
                assert!((combined - separate).abs() < 1e-10,
                    "cost should be additive: combined={combined}, separate={separate}");
            }
        }

        // ====================================================================
        // Api FromStr + Display round-trip
        // ====================================================================

        proptest! {
            #[test]
            fn api_custom_round_trip(s in "[a-z][a-z0-9-]{0,20}") {
                let known = [
                    "anthropic-messages", "openai-completions", "openai-responses", "openai-codex-responses",
                    "azure-openai-responses", "bedrock-converse-stream",
                    "google-generative-ai", "google-gemini-cli", "google-vertex",
                ];
                if !known.contains(&s.as_str()) {
                    let parsed: Api = s.parse().unwrap();
                    assert_eq!(parsed.to_string(), s);
                }
            }

            #[test]
            fn api_never_panics(s in ".*") {
                let _ = s.parse::<Api>(); // must not panic
            }

            #[test]
            fn api_empty_always_rejected(ws in "[ \t]*") {
                if ws.is_empty() {
                    assert!(ws.parse::<Api>().is_err());
                }
            }
        }

        // ====================================================================
        // KnownProvider FromStr + Display round-trip
        // ====================================================================

        proptest! {
            #[test]
            fn provider_custom_round_trip(s in "[a-z][a-z0-9-]{0,20}") {
                let known = [
                    "anthropic", "openai", "google", "google-vertex",
                    "amazon-bedrock", "azure-openai", "azure",
                    "azure-cognitive-services", "github-copilot", "xai",
                    "groq", "cerebras", "openrouter", "mistral",
                ];
                if !known.contains(&s.as_str()) {
                    let parsed: KnownProvider = s.parse().unwrap();
                    assert_eq!(parsed.to_string(), s);
                }
            }

            #[test]
            fn provider_never_panics(s in ".*") {
                let _ = s.parse::<KnownProvider>(); // must not panic
            }
        }

        // ====================================================================
        // ModelCost serde round-trip
        // ====================================================================

        proptest! {
            #[test]
            fn model_cost_serde_round_trip(
                input in 0.0f64..1000.0,
                output in 0.0f64..1000.0,
                cr in 0.0f64..1000.0,
                cw in 0.0f64..1000.0,
            ) {
                let cost = ModelCost { input, output, cache_read: cr, cache_write: cw, audio: None };
                let json = serde_json::to_string(&cost).unwrap();
                let parsed: ModelCost = serde_json::from_str(&json).unwrap();
                assert!((parsed.input - input).abs() < 1e-10);
                assert!((parsed.output - output).abs() < 1e-10);
                assert!((parsed.cache_read - cr).abs() < 1e-10);
                assert!((parsed.cache_write - cw).abs() < 1e-10);
            }
        }
    }
}
