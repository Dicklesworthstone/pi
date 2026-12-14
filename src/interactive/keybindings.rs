use super::commands::model_entry_matches;
use super::*;

impl PiApp {
    pub(super) fn handle_custom_extension_key(&mut self, key: &KeyMsg) -> bool {
        if !self.custom_overlay_input_is_available() {
            return false;
        }
        if key.key_type == KeyType::CtrlC {
            return false;
        }

        if let Some(encoded) = encode_custom_ui_key(key) {
            const MAX_CUSTOM_KEY_QUEUE: usize = 256;
            if self.extension_custom_key_queue.len() >= MAX_CUSTOM_KEY_QUEUE {
                let _ = self.extension_custom_key_queue.pop_front();
            }
            self.extension_custom_key_queue.push_back(encoded);
        }

        true
    }

    /// Format keyboard shortcuts for /hotkeys display.
    ///
    /// Groups actions by category and shows their key bindings.
    pub(super) fn format_hotkeys(&self) -> String {
        crate::keybindings::format_hotkeys(&self.keybindings)
    }

    pub(super) fn resolve_action(&self, candidates: &[AppAction]) -> Option<AppAction> {
        let &first = candidates.first()?;

        // Some bindings are ambiguous and depend on UI state.
        // Example: `ctrl+d` can mean "delete forward" while editing, but "exit" when the editor
        // is empty (legacy behavior).
        if candidates.contains(&AppAction::Exit)
            && self.agent_state == AgentState::Idle
            && self.input.value().is_empty()
        {
            return Some(AppAction::Exit);
        }

        Some(first)
    }

    /// Physical prompt keys remain available when editor actions are rebound.
    /// Input/editor requests retain their own Enter handling.
    pub(super) fn handle_extension_card_navigation(&mut self, key: &KeyMsg) -> bool {
        if key.paste || key.alt {
            return false;
        }
        if self.active_input_card_kind != Some(InputCardKind::Extension) {
            return false;
        }
        if key.key_type == KeyType::Esc {
            return self.dismiss_active_input_card();
        }
        let Some(request) = self.active_extension_ui.as_ref() else {
            return false;
        };
        let input = self.input.value();
        if !input.trim().is_empty() {
            return key.key_type == KeyType::Enter
                && matches!(request.method.as_str(), "confirm" | "select")
                && self.resolve_active_extension_ui_with_line(&input);
        }
        let Some(nav) = self.active_extension_ui_navigation.as_mut() else {
            return false;
        };
        if request.id != nav.request_id {
            return false;
        }
        let count = match request.method.as_str() {
            "confirm" => 2,
            "select" => request
                .payload
                .get("options")
                .and_then(serde_json::Value::as_array)
                .map_or(0, Vec::len),
            _ => 0,
        };
        if count == 0 {
            return false;
        }
        match key.key_type {
            KeyType::Up => nav.selected = (nav.selected + count - 1) % count,
            KeyType::Down => nav.selected = (nav.selected + 1) % count,
            KeyType::Enter => {
                let input = if request.method == "confirm" {
                    if nav.selected == 0 {
                        "yes".to_string()
                    } else {
                        "no".to_string()
                    }
                } else {
                    (nav.selected + 1).to_string()
                };
                return self.resolve_active_extension_ui_with_line(&input);
            }
            _ => return false,
        }
        self.refresh_active_extension_card();
        true
    }

    /// Ask owns unmodified Enter/Esc independently of editor keybindings.
    /// Typed replies use the number/label/Other parser; arrows and Space only
    /// move or toggle choices while the reply editor is empty.
    pub(super) fn handle_ask_card_navigation(&mut self, key: &KeyMsg) -> bool {
        if key.paste || key.alt {
            return false;
        }
        if self.active_input_card_kind != Some(InputCardKind::Ask) {
            return false;
        }
        if key.key_type == KeyType::Esc {
            return self.dismiss_active_ask_ui();
        }
        let input = self.input.value();
        if !input.trim().is_empty() {
            return key.key_type == KeyType::Enter && self.handle_ask_ui_input(&input);
        }
        let Some(card) = self.active_ask_ui.as_mut() else {
            return false;
        };
        let Some(question) = card.request.request.questions.get(card.question_index) else {
            return false;
        };
        let count = question.options.len();
        if count == 0 {
            return false;
        }
        match key.key_type {
            KeyType::Up => card.selected = (card.selected + count - 1) % count,
            KeyType::Down => card.selected = (card.selected + 1) % count,
            KeyType::Space if question.multi => {
                if let Some(index) = card.checked.iter().position(|&i| i == card.selected) {
                    card.checked.remove(index);
                } else {
                    card.checked.push(card.selected);
                }
            }
            KeyType::Enter => {
                let input = if question.multi {
                    if card.checked.is_empty() {
                        return true;
                    }
                    let mut choices = card.checked.clone();
                    choices.sort_unstable();
                    choices
                        .iter()
                        .map(|i| (i + 1).to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                } else {
                    (card.selected + 1).to_string()
                };
                return self.handle_ask_ui_input(&input);
            }
            _ => return false,
        }
        self.refresh_active_ask_card();
        true
    }

    pub(super) fn handle_capability_prompt_key(&mut self, key: &KeyMsg) -> Option<Cmd> {
        let prompt = self.capability_prompt.as_mut()?;

        match key.key_type {
            // Navigate between buttons.
            KeyType::Right | KeyType::Down | KeyType::Tab => prompt.focus_next(),
            KeyType::Left | KeyType::Up => prompt.focus_prev(),
            KeyType::Runes if key.runes == ['l'] => prompt.focus_next(),
            KeyType::Runes if key.runes == ['h'] => prompt.focus_prev(),

            // Confirm selection.
            KeyType::Enter => {
                let action = prompt.selected_action();
                let response = ExtensionUiResponse {
                    id: prompt.request.id.clone(),
                    value: Some(json!({
                        "allow": action.is_allow(),
                        "persist": action.is_persistent(),
                        "remember": action.is_persistent(),
                    })),
                    cancelled: false,
                };
                prompt.cancel_timer();
                self.capability_prompt = None;
                self.send_extension_ui_response(response);
                return self.activate_next_capability_prompt();
            }

            // Escape = deny once.
            KeyType::Esc => {
                let response = ExtensionUiResponse {
                    id: prompt.request.id.clone(),
                    value: Some(json!({
                        "allow": false,
                        "persist": false,
                        "remember": false,
                    })),
                    cancelled: true,
                };
                prompt.cancel_timer();
                self.capability_prompt = None;
                self.send_extension_ui_response(response);
                return self.activate_next_capability_prompt();
            }

            _ => {}
        }

        None
    }

    pub(super) fn handle_paste_event(&mut self, key: &KeyMsg) -> bool {
        if key.key_type != KeyType::Runes || key.runes.is_empty() {
            return false;
        }

        let pasted: String = key.runes.iter().collect();
        let Some((insert, count)) = self.normalize_pasted_paths(&pasted) else {
            return false;
        };

        self.input.insert_string(&insert);
        if count > 0 {
            self.status_message = Some(format!(
                "Attached {} file{}",
                count,
                if count == 1 { "" } else { "s" }
            ));
        }
        true
    }

    fn normalize_pasted_paths(&self, pasted: &str) -> Option<(String, usize)> {
        let mut refs = Vec::new();
        for line in pasted.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let path = self.normalize_pasted_path(trimmed)?;
            refs.push(path);
        }

        if refs.is_empty() {
            return None;
        }

        let mut insert = refs
            .iter()
            .map(|path| format_file_ref(path))
            .collect::<Vec<_>>()
            .join(" ");
        if !insert.ends_with(' ') {
            insert.push(' ');
        }

        Some((insert, refs.len()))
    }

    fn normalize_pasted_path(&self, raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('@') {
            return None;
        }

        let unquoted = strip_wrapping_quotes(trimmed);
        let unescaped = unescape_dragged_path(unquoted);
        let path = file_url_to_path(&unescaped).unwrap_or_else(|| PathBuf::from(&unescaped));
        let resolved = resolve_read_path(path.to_string_lossy().as_ref(), &self.cwd);
        if !resolved.exists() {
            return None;
        }

        Some(path_for_display(&resolved, &self.cwd))
    }

    pub(super) fn insert_file_ref_path(&mut self, path: &Path) {
        let display = path_for_display(path, &self.cwd);
        let mut insert_text = format_file_ref(&display);
        if !insert_text.ends_with(' ') {
            insert_text.push(' ');
        }
        self.input.insert_string(&insert_text);
    }

    #[allow(clippy::missing_const_for_fn)]
    pub(super) fn paste_image_from_clipboard() -> Option<PathBuf> {
        if super::commands::windows_clipboard_images_use_powershell()
            && let Some(path) = paste_image_via_powershell()
        {
            return Some(path);
        }

        #[cfg(all(feature = "clipboard", feature = "image-resize"))]
        {
            use image::ImageEncoder;

            let mut clipboard = ArboardClipboard::new().ok()?;
            let image = clipboard.get_image().ok()?;

            let width = u32::try_from(image.width).ok()?;
            let height = u32::try_from(image.height).ok()?;
            let bytes = image.bytes.into_owned();
            let width_usize = usize::try_from(width).ok()?;
            let height_usize = usize::try_from(height).ok()?;
            let expected = width_usize.checked_mul(height_usize)?.checked_mul(4)?;
            if bytes.len() != expected {
                return None;
            }

            // Under the agent dir, not the system temp dir: `@file` reading
            // is confined to the cwd and the agent dir, so a pasted image
            // saved to /tmp could never be attached.
            let dir = crate::config::Config::global_dir().join("pastes");
            std::fs::create_dir_all(&dir).ok()?;
            let mut temp_file = tempfile::Builder::new()
                .prefix("pi-paste-")
                .suffix(".png")
                .tempfile_in(&dir)
                .ok()?;
            let encoder = image::codecs::png::PngEncoder::new(&mut temp_file);
            if encoder
                .write_image(&bytes, width, height, image::ExtendedColorType::Rgba8)
                .is_err()
            {
                return None;
            }
            let (_file, path) = temp_file.keep().ok()?;
            Some(path)
        }

        #[cfg(not(all(feature = "clipboard", feature = "image-resize")))]
        {
            None
        }
    }

    /// Open external editor with current input text.
    ///
    /// Uses $VISUAL if set, otherwise $EDITOR, otherwise "vi".
    /// Supports editors with arguments like "code --wait" or "vim -u NONE".
    pub(super) fn open_external_editor(&self) -> std::io::Result<String> {
        use std::io::Write;

        // Determine editor command
        let editor = std::env::var("VISUAL")
            .or_else(|_| std::env::var("EDITOR"))
            .unwrap_or_else(|_| "vi".to_string());

        // Create temp file with current editor content
        let mut temp_file = tempfile::NamedTempFile::new()?;
        let current_text = self.input.value();
        temp_file.write_all(current_text.as_bytes())?;
        temp_file.flush()?;

        let temp_path = temp_file.path().to_path_buf();

        // Pause terminal UI so the external editor can use the terminal correctly
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(std::io::stdout(), crossterm::terminal::LeaveAlternateScreen);

        // Spawn editor via shell to handle EDITOR with arguments (e.g., "code --wait")
        // The shell properly handles quoting, arguments, and PATH lookup
        #[cfg(unix)]
        let status = std::process::Command::new("sh")
            .env_remove("OSC7577_TOKEN")
            .args(["-c", &format!("{editor} \"$1\"")])
            .arg("--") // separator for positional args
            .arg(&temp_path)
            .status();

        #[cfg(not(unix))]
        let status = std::process::Command::new("cmd")
            .env_remove("OSC7577_TOKEN")
            .args(["/c", &format!("{} \"{}\"", editor, temp_path.display())])
            .status();

        // Resume terminal UI
        let _ = crossterm::execute!(std::io::stdout(), crossterm::terminal::EnterAlternateScreen);
        let _ = crossterm::terminal::enable_raw_mode();
        let _ = crossterm::execute!(
            std::io::stdout(),
            crossterm::terminal::Clear(crossterm::terminal::ClearType::All)
        );

        let status = status?;

        if !status.success() {
            return Err(std::io::Error::other(format!(
                "Editor exited with status: {status}"
            )));
        }

        // Read back the edited content
        let new_text = std::fs::read_to_string(&temp_path)?;
        Ok(new_text)
    }

    /// Navigate to previous history entry.
    fn navigate_history_back(&mut self) {
        if !self.history.has_entries() {
            return;
        }

        self.history.cursor_up();
        self.apply_history_selection();
    }

    /// Navigate to next history entry.
    fn navigate_history_forward(&mut self) {
        // Avoid clearing the editor when the user hasn't entered history navigation.
        if self.history.cursor_is_empty() {
            return;
        }

        self.history.cursor_down();
        self.apply_history_selection();
    }

    fn apply_history_selection(&mut self) {
        self.park_fork_draft();
        let selected = self.history.selected_value();
        if selected.is_empty() {
            self.input.reset();
        } else {
            self.input.set_value(selected);
        }
    }

    fn handle_double_escape_action(&mut self) -> (bool, Option<Cmd>) {
        let action = self
            .config
            .double_escape_action
            .as_deref()
            .unwrap_or("tree")
            .trim();
        if action.eq_ignore_ascii_case("none") {
            self.last_escape_time = None;
            return (false, None);
        }
        let now = std::time::Instant::now();
        if let Some(last_time) = self.last_escape_time
            && now.duration_since(last_time) < std::time::Duration::from_millis(500)
        {
            self.last_escape_time = None;
            return (true, self.trigger_double_escape_action());
        }
        self.last_escape_time = Some(now);
        (false, None)
    }

    fn trigger_double_escape_action(&mut self) -> Option<Cmd> {
        let raw_action = self
            .config
            .double_escape_action
            .as_deref()
            .unwrap_or("tree")
            .trim();
        let action = raw_action.to_ascii_lowercase();
        match action.as_str() {
            "none" => None,
            "tree" => self.handle_slash_command(SlashCommand::Tree, ""),
            "fork" => self.handle_slash_command(SlashCommand::Fork, ""),
            _ => {
                self.status_message = Some(format!(
                    "Unknown doubleEscapeAction: {raw_action} (expected tree, fork, or none)"
                ));
                self.handle_slash_command(SlashCommand::Tree, "")
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub fn cycle_model(&mut self, delta: i32) {
        if self.agent_state != AgentState::Idle || self.model_selection.is_some() {
            self.status_message = Some("Cannot switch models while processing".to_string());
            return;
        }
        if let Err(error) = self.refresh_runtime_model_choices() {
            self.status_message = Some(error);
            return;
        }

        let scope_configured = self
            .config
            .enabled_models
            .as_ref()
            .is_some_and(|patterns| !patterns.is_empty());
        let use_scope = scope_configured || !self.model_scope.is_empty();
        let mut fell_back_to_available = false;
        let mut candidates = if use_scope {
            self.model_scope.clone()
        } else {
            self.available_models.clone()
        };
        if use_scope && !candidates.is_empty() && self.extensions.is_some() {
            let registry = self.agent.try_lock().ok().and_then(|agent| {
                agent
                    .handle
                    .session()
                    .model_registry_snapshot()
                    .ok()
                    .flatten()
            });
            let Some(registry) = registry else {
                self.status_message = Some("Model catalog unavailable; try again".to_string());
                return;
            };
            candidates = registry
                .refresh_model_choices(&candidates, false)
                .into_iter()
                .cloned()
                .collect();
            if candidates.is_empty() {
                self.status_message = Some("No scoped models remain registered".to_string());
                return;
            }
        }
        if use_scope && candidates.is_empty() {
            candidates.clone_from(&self.available_models);
            fell_back_to_available = true;
        }

        candidates.sort_by(|a, b| {
            let left = format!("{}/{}", a.model.provider, a.model.id);
            let right = format!("{}/{}", b.model.provider, b.model.id);
            left.cmp(&right)
        });
        candidates.dedup_by(|left, right| model_entry_matches(left, right));

        if candidates.is_empty() {
            self.status_message = Some("No models available".to_string());
            return;
        }

        let current_index = candidates
            .iter()
            .position(|entry| model_entry_matches(entry, &self.model_entry));

        let next_index = current_index.map_or_else(
            || {
                if delta >= 0 { 0 } else { candidates.len() - 1 }
            },
            |idx| {
                if delta >= 0 {
                    (idx + 1) % candidates.len()
                } else {
                    idx.checked_sub(1).unwrap_or(candidates.len() - 1)
                }
            },
        );

        let next = candidates[next_index].clone();

        if model_entry_matches(&next, &self.model_entry) {
            self.status_message = Some(if use_scope && !fell_back_to_available {
                "Only one model in scope".to_string()
            } else {
                "Only one model available".to_string()
            });
            return;
        }

        if let Err(message) = self.request_manual_model_selection(&next, "cycle") {
            self.status_message = Some(message);
        } else if fell_back_to_available {
            let prefix = "No scoped models matched; cycling all available models.";
            if let Some(request) = self.model_selection.as_mut() {
                request.status_prefix = Some(prefix.to_string());
            }
            self.status_message = Some(format!(
                "{prefix} Switching model to {}...",
                next.model.display_label()
            ));
        }
    }

    pub(super) fn cycle_thinking_level(&mut self) {
        let next = {
            let Ok(agent_guard) = self.agent.try_lock() else {
                self.status_message = Some("Agent busy; try again".to_string());
                return;
            };
            let Ok(session_guard) = self.session.try_lock() else {
                self.status_message = Some("Session busy; try again".to_string());
                return;
            };
            let entry = agent_guard
                .handle
                .session()
                .current_model_entry()
                .unwrap_or_else(|| self.model_entry.clone());
            let levels = entry.available_thinking_levels();
            if levels.len() <= 1 {
                self.status_message = Some(if entry.has_fixed_reasoning() {
                    "This model uses fixed reasoning (always on); its effort cannot be changed"
                        .to_string()
                } else {
                    "Current model does not support thinking".to_string()
                });
                return;
            }
            let current = session_guard
                .effective_thinking_level_for_current_path()
                .as_deref()
                .and_then(|value| value.parse::<crate::model::ThinkingLevel>().ok())
                .or_else(|| agent_guard.stream_options().thinking_level)
                .unwrap_or_default();
            let current_index = levels
                .iter()
                .position(|level| *level == current)
                .unwrap_or(0);
            levels[(current_index + 1) % levels.len()]
        };
        if let Err(error) = self.request_manual_thinking_selection(next) {
            self.status_message = Some(error);
        }
    }

    pub(super) fn quit_cmd(&mut self) -> Cmd {
        self.program_resume.user_quit();
        self.retire_login();
        self.abort_agent();
        if let Some(handle) = self.abort_handle.take() {
            handle.abort();
        }
        self.invalidate_input_cards_for_turn_end();
        self.tree_ui = None;
        self.extension_custom_active = false;
        self.extension_custom_key_queue.clear();
        self.extension_custom_overlay = None;
        if let Some(ask_tool) = &self.ask_tool {
            ask_tool.close_channel_ui();
        }
        if let Some(manager) = &self.extensions {
            manager.close_ui_sender_and_cancel_pending();
        }

        // Schedule a guaranteed bridge shutdown instead of a lossy try_send so quit
        // still unwinds when the bounded event queue is already saturated.
        let shutdown_tx = self.event_tx.clone();
        self.runtime_handle.spawn(async move {
            let shutdown_cx = Cx::for_request();
            super::enqueue_ui_shutdown(&shutdown_tx, &shutdown_cx).await;
        });

        // Drop the async → bubbletea bridge sender so bubbletea can shut down cleanly.
        // Without this, bubbletea's external forwarder thread can block on `recv()` during quit.
        let (tx, _rx) = mpsc::channel::<PiMsg>(1);
        drop(std::mem::replace(&mut self.event_tx, tx));
        quit()
    }

    /// Handle an action dispatched from the keybindings layer.
    ///
    /// Returns `Some(Cmd)` if a command should be executed,
    /// `None` if the action was handled without a command.
    #[allow(clippy::too_many_lines)]
    pub(super) fn handle_action(&mut self, action: AppAction, key: &KeyMsg) -> Option<Cmd> {
        match action {
            // =========================================================
            // Application actions
            // =========================================================
            AppAction::Interrupt => {
                if self.retire_login() {
                    self.last_escape_time = None;
                    self.status_message = Some("Login cancelled".to_string());
                    return None;
                }
                // Escape generically dismisses whichever input card owns the
                // editor (bd-1qol9): ask cards resolve as dismissed and
                // extension prompts as cancelled, WITHOUT aborting the
                // provider turn. Only when no card is pending does Escape
                // fall through to busy-turn interruption semantics.
                if self.has_pending_input_card() && self.dismiss_active_input_card() {
                    return None;
                }
                // Escape: Abort if processing, otherwise context-dependent
                if self.agent_state != AgentState::Idle {
                    self.last_escape_time = None;
                    let restored = self.restore_queued_messages_to_editor(true);
                    if restored > 0 {
                        self.status_message = Some(format!(
                            "Restored {restored} queued message{}",
                            if restored == 1 { "" } else { "s" }
                        ));
                    } else {
                        self.status_message = Some("Aborting request...".to_string());
                    }
                    return None;
                }
                if key.key_type == KeyType::Esc {
                    let (triggered, cmd) = self.handle_double_escape_action();
                    if triggered {
                        return cmd;
                    }
                }
                // When idle, Escape exits multi-line mode (but does NOT quit)
                if key.key_type == KeyType::Esc && self.input_mode == InputMode::MultiLine {
                    self.input_mode = InputMode::SingleLine;
                    self.set_input_height(3);
                    self.status_message = Some("Single-line mode".to_string());
                }
                // Legacy behavior: Escape when idle does nothing (no quit)
                None
            }
            AppAction::Clear | AppAction::Copy => {
                if self.retire_login() {
                    self.last_ctrlc_time = Some(std::time::Instant::now());
                    self.status_message = Some("Login cancelled".to_string());
                    return None;
                }
                // Ctrl+C: abort if processing, clear editor if has text, or quit on double-tap
                // Note: Copy and Clear both bound to Ctrl+C - Copy takes precedence in lookup
                // When selection is implemented, Copy should only trigger with active selection
                if self.agent_state != AgentState::Idle {
                    self.abort_agent();
                    self.status_message = Some("Aborting request...".to_string());
                    return None;
                }

                // If editor has text, clear it
                let editor_text = self.input.value();
                if !editor_text.is_empty() || self.fork_draft.is_some() {
                    self.fork_draft = None;
                    self.input.reset();
                    self.last_ctrlc_time = Some(std::time::Instant::now());
                    self.status_message = Some("Input cleared".to_string());
                    return None;
                }

                // Editor is empty - check for double-tap to quit
                let now = std::time::Instant::now();
                if let Some(last_time) = self.last_ctrlc_time {
                    // Double-tap within 500ms quits
                    if now.duration_since(last_time) < std::time::Duration::from_millis(500) {
                        return Some(self.quit_cmd());
                    }
                }
                // Record this Ctrl+C and show hint
                self.last_ctrlc_time = Some(now);
                self.status_message = Some("Press Ctrl+C again to quit".to_string());
                None
            }
            AppAction::PasteImage => {
                if let Some(path) = Self::paste_image_from_clipboard() {
                    self.insert_file_ref_path(&path);
                    self.status_message = Some("Image attached".to_string());
                }
                None
            }
            AppAction::Exit => {
                // Ctrl+D: Exit only when editor is empty (legacy behavior)
                if (self.agent_state == AgentState::Idle || self.login_attempt.is_some())
                    && self.input.value().is_empty()
                {
                    return Some(self.quit_cmd());
                }
                // Editor has text - don't consume, let TextArea handle as delete char forward
                None
            }
            AppAction::Suspend => {
                // Ctrl+Z: Suspend to background (Unix only)
                #[cfg(unix)]
                {
                    use std::process::Command;
                    // Send SIGTSTP to our process. When resumed via `fg`, status() returns
                    // and we show the resumed message.
                    let pid = std::process::id().to_string();
                    let _ = Command::new("kill")
                        .env_remove("OSC7577_TOKEN")
                        .args(["-TSTP", &pid])
                        .status();
                    self.program_resume.regained_terminal();
                    self.status_message = Some("Resumed from background".to_string());
                }
                #[cfg(not(unix))]
                {
                    self.status_message =
                        Some("Suspend not supported on this platform".to_string());
                }
                None
            }
            AppAction::ExternalEditor => {
                // Ctrl+G: Open external editor with current input
                if self.agent_state != AgentState::Idle {
                    self.status_message = Some("Cannot open editor while processing".to_string());
                    return None;
                }
                match self.open_external_editor() {
                    Ok(new_text) => {
                        self.input.set_value(&new_text);
                        self.status_message = Some("Editor content loaded".to_string());
                    }
                    Err(e) => {
                        self.status_message = Some(format!("Editor error: {e}"));
                    }
                }
                self.program_resume.regained_terminal();
                None
            }
            AppAction::Help => self.handle_slash_command(SlashCommand::Help, ""),
            AppAction::OpenSettings => self.handle_slash_command(SlashCommand::Settings, ""),

            // =========================================================
            // Models & thinking
            // =========================================================
            AppAction::CycleModelForward => {
                self.cycle_model(1);
                None
            }
            AppAction::CycleModelBackward => {
                self.cycle_model(-1);
                None
            }
            AppAction::CycleThinkingLevel => {
                self.cycle_thinking_level();
                None
            }
            AppAction::SelectModel => {
                self.open_model_selector_configured_only();
                None
            }

            // =========================================================
            // Text input actions
            // =========================================================
            AppAction::Submit => {
                if self.login_attempt.is_some() {
                    let value = self.input.value();
                    return self.submit_message(value.trim());
                }
                // A pending ask/extension card owns the input line. Cards
                // only ever arrive mid-turn (the tool that raised them is
                // still executing), so this must run before the busy gate
                // below — otherwise the answer is silently queued as a
                // steering message and the card can never be answered
                // (gh #184).
                if let Some(cmd) = self.submit_pending_card_answer() {
                    return cmd;
                }
                // Enter: Submit when idle, queue steering when busy
                if self.agent_state != AgentState::Idle {
                    self.queue_input(QueuedMessageKind::Steering);
                    return None;
                }
                if self.input_mode == InputMode::MultiLine {
                    // In multi-line mode, Enter inserts a newline (Alt+Enter submits).
                    self.input.insert_rune('\n');
                    return None;
                }
                let value = self.input.value();
                if !value.trim().is_empty() {
                    return self.submit_message(value.trim());
                }
                // Don't consume - let TextArea handle Enter if needed
                None
            }
            AppAction::FollowUp => {
                if self.login_attempt.is_some() {
                    let value = self.input.value();
                    return self.submit_message(value.trim());
                }
                // Alt+Enter: queue follow-up when busy. When idle, toggles multi-line mode if the
                // editor is empty; otherwise it submits like Enter.
                if let Some(cmd) = self.submit_pending_card_answer() {
                    return cmd;
                }
                if self.agent_state != AgentState::Idle {
                    self.queue_input(QueuedMessageKind::FollowUp);
                    return None;
                }
                let value = self.input.value();
                if self.input_mode == InputMode::SingleLine && value.trim().is_empty() {
                    self.input_mode = InputMode::MultiLine;
                    self.set_input_height(6);
                    self.status_message = Some("Multi-line mode".to_string());
                    return None;
                }
                if !value.trim().is_empty() {
                    return self.submit_message(value.trim());
                }
                None
            }
            AppAction::NewLine => {
                self.input.insert_rune('\n');
                self.input_mode = InputMode::MultiLine;
                self.set_input_height(6);
                None
            }

            // =========================================================
            // Cursor movement (history navigation in single-line mode)
            // =========================================================
            AppAction::CursorUp => {
                if self.agent_state == AgentState::Idle && self.input_mode == InputMode::SingleLine
                {
                    self.navigate_history_back();
                }
                // In multi-line mode, let TextArea handle cursor movement
                None
            }
            AppAction::CursorDown => {
                if self.agent_state == AgentState::Idle && self.input_mode == InputMode::SingleLine
                {
                    self.navigate_history_forward();
                }
                None
            }

            // =========================================================
            // Viewport scrolling
            // =========================================================
            AppAction::PageUp => {
                // Sync viewport content and height so page_up() has correct
                // line count and page size.  Save/restore y_offset across
                // set_content() which can clamp or reset the offset.
                let saved_offset = self.conversation_viewport.y_offset();
                let content = self.build_conversation_content();
                let effective = self.view_effective_conversation_height().max(1);
                self.conversation_viewport.height = effective;
                self.conversation_viewport.set_content(content.trim_end());
                self.conversation_viewport.set_y_offset(saved_offset);
                self.conversation_viewport.page_up();
                self.follow_stream_tail = false;
                None
            }
            AppAction::PageDown => {
                // Sync viewport content and height so page_down() has correct
                // line count and page size.  Save/restore y_offset across
                // set_content() which can clamp or reset the offset.
                let saved_offset = self.conversation_viewport.y_offset();
                let content = self.build_conversation_content();
                let effective = self.view_effective_conversation_height().max(1);
                self.conversation_viewport.height = effective;
                self.conversation_viewport.set_content(content.trim_end());
                self.conversation_viewport.set_y_offset(saved_offset);
                self.conversation_viewport.page_down();
                // Re-enable auto-follow if the user scrolled back to the
                // bottom. Content/height were synced just above, so the
                // viewport's own at_bottom() avoids a second full
                // conversation rebuild (bd-k4l7w).
                if self.conversation_viewport.at_bottom() {
                    self.follow_stream_tail = true;
                }
                None
            }

            // =========================================================
            // Autocomplete
            // =========================================================
            AppAction::Tab => {
                if self.agent_state != AgentState::Idle || self.session_picker.is_some() {
                    return None;
                }

                let text = self.input.value();
                if text.trim().is_empty() {
                    self.autocomplete.close();
                    return None;
                }

                let cursor = self.input.cursor_byte_offset();
                let response = self.autocomplete.provider.suggest(&text, cursor);

                if response.items.is_empty() {
                    self.autocomplete.close();
                    return None;
                }

                if response.items.len() == 1
                    && response
                        .items
                        .first()
                        .is_some_and(|item| item.kind == AutocompleteItemKind::Path)
                {
                    let item = response.items[0].clone();
                    self.autocomplete.replace_range = response.replace;
                    self.accept_autocomplete(&item);
                    self.autocomplete.close();
                    return None;
                }

                self.autocomplete.open_with(response);
                None
            }

            // =========================================================
            // Message queue actions
            // =========================================================
            AppAction::Dequeue => {
                let restored = self.restore_queued_messages_to_editor(false);
                if restored == 0 {
                    self.status_message = Some("No queued messages to restore".to_string());
                } else {
                    self.status_message = Some(format!(
                        "Restored {restored} queued message{}",
                        if restored == 1 { "" } else { "s" }
                    ));
                }
                None
            }

            // =========================================================
            // Display actions
            // =========================================================
            AppAction::ToggleThinking => {
                self.thinking_visible = !self.thinking_visible;
                self.message_render_cache.invalidate_all();
                let content = self.build_conversation_content();
                let effective = self.view_effective_conversation_height().max(1);
                self.conversation_viewport.height = effective;
                self.conversation_viewport.set_content(content.trim_end());
                self.status_message = Some(if self.thinking_visible {
                    "Thinking shown".to_string()
                } else {
                    "Thinking hidden".to_string()
                });
                None
            }
            AppAction::ExpandTools => {
                self.tools_expanded = !self.tools_expanded;
                // When expanding globally, also reset per-message collapse for
                // all tools so they show expanded. When collapsing globally,
                // the global flag is enough (render checks both).
                if self.tools_expanded {
                    for msg in &mut self.messages {
                        if msg.role == MessageRole::Tool {
                            msg.collapsed = false;
                        }
                    }
                }
                self.message_render_cache.invalidate_all();
                let content = self.build_conversation_content();
                let effective = self.view_effective_conversation_height().max(1);
                self.conversation_viewport.height = effective;
                self.conversation_viewport.set_content(content.trim_end());
                self.status_message = Some(if self.tools_expanded {
                    "Tool output expanded".to_string()
                } else {
                    "Tool output collapsed".to_string()
                });
                None
            }

            // =========================================================
            // Branch navigation
            // =========================================================
            AppAction::BranchPicker => {
                self.open_branch_picker();
                None
            }
            AppAction::BranchNextSibling => {
                self.cycle_sibling_branch(true);
                None
            }
            AppAction::BranchPrevSibling => {
                self.cycle_sibling_branch(false);
                None
            }

            // Editor-native and picker-specific actions fall through to the
            // focused component when PiApp does not need to intercept them.
            _ => None,
        }
    }

    /// Determine if an action should be consumed (not forwarded to TextArea).
    ///
    /// Some actions need to be consumed even when `handle_action` returns `None`,
    /// to prevent the TextArea from also handling the key.
    pub(super) fn should_consume_action(&self, action: AppAction) -> bool {
        match action {
            // History navigation and Submit consume in single-line mode (otherwise TextArea
            // handles arrow keys or inserts a newline on Enter)
            AppAction::CursorUp | AppAction::CursorDown => {
                self.agent_state == AgentState::Idle && self.input_mode == InputMode::SingleLine
            }

            // Exit (Ctrl+D) only consumed when editor is empty (otherwise deleteCharForward)
            AppAction::Exit => {
                self.agent_state == AgentState::Idle && self.input.value().is_empty()
            }

            // Viewport scrolling should always be consumed.
            // FollowUp (Alt+Enter) should be consumed so TextArea doesn't insert text.
            // NewLine is handled directly (Shift+Enter / Ctrl+Enter).
            // Interrupt/Clear/Copy are always consumed.
            // Suspend/ExternalEditor are always consumed.
            // Tab is consumed (autocomplete).
            AppAction::PageUp
            | AppAction::PageDown
            | AppAction::CycleModelForward
            | AppAction::CycleModelBackward
            | AppAction::CycleThinkingLevel
            | AppAction::ToggleThinking
            | AppAction::ExpandTools
            | AppAction::FollowUp
            | AppAction::NewLine
            | AppAction::Submit
            | AppAction::Dequeue
            | AppAction::Interrupt
            | AppAction::Clear
            | AppAction::Copy
            | AppAction::PasteImage
            | AppAction::Suspend
            | AppAction::ExternalEditor
            | AppAction::Help
            | AppAction::OpenSettings
            | AppAction::Tab
            | AppAction::BranchPicker
            | AppAction::BranchNextSibling
            | AppAction::BranchPrevSibling
            | AppAction::SelectModel => true,

            // Other actions pass through to TextArea
            _ => false,
        }
    }
}

fn encode_custom_ui_key(key: &KeyMsg) -> Option<String> {
    let control = |byte: u8| Some(char::from(byte).to_string());
    match key.key_type {
        KeyType::Runes => {
            if key.runes.is_empty() {
                None
            } else {
                let text: String = key.runes.iter().collect();
                if key.alt {
                    Some(format!("\u{1b}{text}"))
                } else {
                    Some(text)
                }
            }
        }
        KeyType::Space => Some(" ".to_string()),
        KeyType::Enter | KeyType::ShiftEnter | KeyType::CtrlEnter | KeyType::CtrlShiftEnter => {
            Some("\r".to_string())
        }
        KeyType::Tab => Some("\t".to_string()),
        KeyType::ShiftTab => Some("\u{1b}[Z".to_string()),
        KeyType::Esc => Some("\u{1b}".to_string()),
        KeyType::Backspace | KeyType::CtrlH => Some("\u{7f}".to_string()),
        KeyType::Up => Some("\u{1b}[A".to_string()),
        KeyType::Down => Some("\u{1b}[B".to_string()),
        KeyType::Right => Some("\u{1b}[C".to_string()),
        KeyType::Left => Some("\u{1b}[D".to_string()),
        KeyType::Home => Some("\u{1b}[H".to_string()),
        KeyType::End => Some("\u{1b}[F".to_string()),
        KeyType::PgUp => Some("\u{1b}[5~".to_string()),
        KeyType::PgDown => Some("\u{1b}[6~".to_string()),
        KeyType::Delete => Some("\u{1b}[3~".to_string()),
        KeyType::Insert => Some("\u{1b}[2~".to_string()),
        KeyType::CtrlA => control(0x01),
        KeyType::CtrlB => control(0x02),
        KeyType::CtrlD => control(0x04),
        KeyType::CtrlE => control(0x05),
        KeyType::CtrlF => control(0x06),
        KeyType::CtrlG => control(0x07),
        KeyType::CtrlJ => control(0x0a),
        KeyType::CtrlK => control(0x0b),
        KeyType::CtrlL => control(0x0c),
        KeyType::CtrlN => control(0x0e),
        KeyType::CtrlO => control(0x0f),
        KeyType::CtrlP => control(0x10),
        KeyType::CtrlQ => control(0x11),
        KeyType::CtrlR => control(0x12),
        KeyType::CtrlS => control(0x13),
        KeyType::CtrlT => control(0x14),
        KeyType::CtrlU => control(0x15),
        KeyType::CtrlV => control(0x16),
        KeyType::CtrlW => control(0x17),
        KeyType::CtrlX => control(0x18),
        KeyType::CtrlY => control(0x19),
        KeyType::CtrlZ => control(0x1a),
        KeyType::Null => control(0x00),
        _ => None,
    }
}

/// Encode in memory, then write binary bytes to the file descriptor inherited
/// from Pi. No workspace path or clipboard content is interpreted as script.
const CLIPBOARD_BITMAP_TO_PNG: &str = r"
if ($null -eq $img) { exit 1 }
$png = New-Object System.IO.MemoryStream
try {
    $img.Save($png, [System.Drawing.Imaging.ImageFormat]::Png)
    $png.Position = 0
    $out = [Console]::OpenStandardOutput()
    $png.CopyTo($out)
    $out.Flush()
} finally {
    $png.Dispose()
    $img.Dispose()
}";

fn windows_powershell() -> Option<std::process::Command> {
    // Native Windows searches the current directory for unqualified programs.
    // Invoke the system installation even when Pi runs in an untrusted project.
    let executable = if cfg!(windows) {
        let root = PathBuf::from(std::env::var_os("SystemRoot")?);
        if !root.is_absolute() {
            return None;
        }
        root.join("System32/WindowsPowerShell/v1.0/powershell.exe")
    } else {
        PathBuf::from("powershell.exe")
    };
    let mut command = std::process::Command::new(executable);
    command.env_remove("OSC7577_TOKEN");
    command.args([
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-STA",
        "-Command",
    ]);
    Some(command)
}

fn paste_image_via_powershell() -> Option<PathBuf> {
    let dir = crate::config::Config::global_dir().join("pastes");
    std::fs::create_dir_all(&dir).ok()?;
    let mut command = windows_powershell()?;
    command.arg(format!(
        "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Windows.Forms; \
         Add-Type -AssemblyName System.Drawing; \
         $img = [System.Windows.Forms.Clipboard]::GetImage(); {CLIPBOARD_BITMAP_TO_PNG}"
    ));
    capture_clipboard_png(&mut command, &dir, std::time::Duration::from_secs(10))
}

fn capture_clipboard_png(
    command: &mut std::process::Command,
    dir: &Path,
    timeout: std::time::Duration,
) -> Option<PathBuf> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let mut png = tempfile::Builder::new()
        .prefix("pi-paste-")
        .suffix(".png")
        .tempfile_in(dir)
        .ok()?;
    command
        .stdin(Stdio::null())
        .stdout(png.reopen().ok()?)
        .stderr(Stdio::null());
    crate::tools::isolate_command_process_group(command);
    let child = crate::tools::spawn_command_with_job_discipline(command).ok()?;
    let mut child =
        crate::tools::ProcessGuard::new(child, crate::tools::ProcessCleanupMode::ProcessGroupTree);
    let started = Instant::now();
    while child.try_wait_child().ok()?.is_none() {
        if started.elapsed() >= timeout {
            let _ = child.terminate_and_wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    // Retire any descendants still holding the writable output before
    // validating or handing its path to the composer.
    if !child.terminate_and_wait().ok()?.success() {
        return None;
    }
    let file = png.as_file_mut();
    let mut header = [0_u8; 33];
    file.read_exact(&mut header).ok()?;
    if !header.starts_with(b"\x89PNG\r\n\x1a\n")
        || crate::terminal_images::image_dimensions(&header).is_none()
    {
        return None;
    }
    let mut end = [0_u8; 12];
    file.seek(SeekFrom::End(-12)).ok()?;
    file.read_exact(&mut end).ok()?;
    if end != *b"\0\0\0\0IEND\xaeB\x60\x82" {
        return None;
    }
    let (_file, path) = png.keep().ok()?;
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{Agent, AgentConfig};
    use crate::config::Config;
    use crate::model::{StreamEvent, Usage};
    use crate::models::ModelEntry;
    use crate::provider::{Context, InputType, Model, ModelCost, Provider, StreamOptions};
    use crate::resources::{ResourceCliOptions, ResourceLoader};
    use crate::session::Session;
    use crate::tools::{Tool, ToolRegistry};
    use asupersync::channel::mpsc;
    use asupersync::runtime::RuntimeBuilder;
    use futures::stream;
    use std::collections::HashMap;
    use std::path::Path;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::OnceLock;

    struct DummyProvider;

    #[async_trait::async_trait]
    impl Provider for DummyProvider {
        fn name(&self) -> &'static str {
            "dummy"
        }

        fn api(&self) -> &'static str {
            "dummy"
        }

        fn model_id(&self) -> &'static str {
            "dummy-model"
        }

        async fn stream(
            &self,
            _context: &Context<'_>,
            _options: &StreamOptions,
        ) -> crate::error::Result<
            Pin<Box<dyn futures::Stream<Item = crate::error::Result<StreamEvent>> + Send>>,
        > {
            Ok(Box::pin(stream::empty()))
        }
    }

    fn runtime() -> &'static asupersync::runtime::Runtime {
        static RT: OnceLock<asupersync::runtime::Runtime> = OnceLock::new();
        RT.get_or_init(|| {
            RuntimeBuilder::multi_thread()
                .blocking_threads(1, 8)
                .build()
                .expect("build runtime")
        })
    }

    fn runtime_handle() -> asupersync::runtime::RuntimeHandle {
        runtime().handle()
    }

    fn model_entry(
        provider: &str,
        id: &str,
        api_key: Option<&str>,
        headers: HashMap<String, String>,
    ) -> ModelEntry {
        ModelEntry {
            model: Model {
                id: id.to_string(),
                name: id.to_string(),
                api: "openai-completions".to_string(),
                provider: provider.to_string(),
                base_url: "https://example.invalid".to_string(),
                reasoning: true,
                input: vec![InputType::Text],
                cost: ModelCost {
                    audio: None,
                    input: 0.0,
                    output: 0.0,
                    cache_read: 0.0,
                    cache_write: 0.0,
                },
                context_window: 128_000,
                max_tokens: 8_192,
                headers: HashMap::new(),
            },
            api_key: api_key.map(str::to_string),
            headers,
            auth_header: true,
            compat: None,
            oauth_config: None,
        }
    }

    fn build_test_app_with_event_rx(
        current: ModelEntry,
        available: Vec<ModelEntry>,
    ) -> (PiApp, mpsc::Receiver<PiMsg>) {
        let provider: Arc<dyn Provider> = Arc::new(DummyProvider);
        let agent = Agent::new(
            provider,
            ToolRegistry::new(&[], Path::new("."), None),
            AgentConfig::default(),
        );
        let session = Arc::new(asupersync::sync::Mutex::new(Session::in_memory()));
        let resources = ResourceLoader::empty(false);
        let resource_cli = ResourceCliOptions {
            no_skills: false,
            no_prompt_templates: false,
            no_extensions: false,
            no_themes: false,
            skill_paths: Vec::new(),
            prompt_paths: Vec::new(),
            extension_paths: Vec::new(),
            theme_paths: Vec::new(),
        };
        let (event_tx, event_rx) = mpsc::channel(64);
        let config = Config {
            last_changelog_version: Some(crate::platform::VERSION.to_string()),
            ..Config::default()
        };
        (
            PiApp::new(
                agent,
                session,
                config,
                resources,
                resource_cli,
                Path::new(".").to_path_buf(),
                current,
                Vec::new(),
                available,
                None,
                Vec::new(),
                event_tx,
                runtime_handle(),
                false,
                false,
                None,
                Some(KeyBindings::new()),
                Vec::new(),
                Usage::default(),
                None,
            ),
            event_rx,
        )
    }

    fn build_test_app(current: ModelEntry, available: Vec<ModelEntry>) -> PiApp {
        let (app, _event_rx) = build_test_app_with_event_rx(current, available);
        app
    }

    fn build_prompt_key_test_app() -> PiApp {
        let current = model_entry("openai", "gpt-4o-mini", Some("test-key"), HashMap::new());
        let mut app = build_test_app(current.clone(), vec![current]);
        let dir = tempfile::tempdir().expect("keybindings directory");
        let path = dir.path().join("keybindings.json");
        std::fs::write(&path, r#"{"submit": [], "interrupt": []}"#).expect("write keybindings");
        app.keybindings = KeyBindings::load(&path).expect("load keybindings");
        app
    }

    fn keyboard_ask_request() -> crate::ask::AskRequest {
        serde_json::from_value(json!({
            "questions": [
                {"id": "choice", "question": "Which option?", "options": [
                    {"label": "Alpha"}, {"label": "Beta"}
                ]},
                {"id": "other", "question": "Anything else?", "options": [
                    {"label": "Yes"}, {"label": "No"}
                ]}
            ]
        }))
        .expect("valid ask request")
    }

    #[test]
    fn ask_typed_enter_works_with_submit_unbound_and_restores_the_draft() {
        let mut app = build_prompt_key_test_app();
        let tool = crate::ask::AskTool::new(crate::ask::AskPolicy::Error);
        let (tx, mut rx) = mpsc::channel(1);
        tool.install_channel_ui(tx);
        app.ask_tool = Some(tool.clone());
        let mut pending = Box::pin(tool.prompt_installed(keyboard_ask_request()));
        let request = runtime().block_on(async {
            assert!(futures::poll!(pending.as_mut()).is_pending());
            rx.recv(&Cx::for_request()).await.expect("ask reaches UI")
        });
        app.input.set_value("draft before the question");
        let _ = app.handle_pi_message(PiMsg::AskUiRequest(request));
        app.agent_state = AgentState::ToolRunning;

        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Down)));
        assert_eq!(app.active_ask_ui.as_ref().unwrap().selected, 1);
        app.input.set_value("1");
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Enter)));
        let card = app.active_ask_ui.as_ref().expect("second question remains");
        assert_eq!(card.question_index, 1);
        assert_eq!(card.answers[0].selected, vec!["Alpha"]);
        assert!(app.input.value().is_empty());

        app.input.set_value("custom answer with spaces");
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Space)));
        assert!(app.active_ask_ui.as_ref().unwrap().checked.is_empty());
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Enter)));
        assert!(app.active_ask_ui.is_none());
        assert_eq!(app.input.value(), "draft before the question");
        assert!(app.message_queue.lock().unwrap().pop_steering().is_empty());
        let response = runtime().block_on(pending).expect("ask is answered");
        assert!(!response.dismissed);
        assert_eq!(response.answers[0].selected, vec!["Alpha"]);
        assert_eq!(
            response.answers[1].other.as_deref(),
            Some("custom answer with spaces")
        );
    }

    #[test]
    fn ask_escape_with_interrupt_unbound_dismisses_a_typed_answer() {
        let mut app = build_prompt_key_test_app();
        let tool = crate::ask::AskTool::new(crate::ask::AskPolicy::Error);
        let (tx, mut rx) = mpsc::channel(1);
        tool.install_channel_ui(tx);
        app.ask_tool = Some(tool.clone());
        let mut pending = Box::pin(tool.prompt_installed(keyboard_ask_request()));
        let request = runtime().block_on(async {
            assert!(futures::poll!(pending.as_mut()).is_pending());
            rx.recv(&Cx::for_request()).await.expect("ask reaches UI")
        });
        app.input.set_value("parked prompt");
        let _ = app.handle_pi_message(PiMsg::AskUiRequest(request));
        app.agent_state = AgentState::ToolRunning;
        app.input.set_value("unfinished answer");
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Esc)));
        assert!(app.active_ask_ui.is_none());
        assert_eq!(app.input.value(), "parked prompt");
        assert_eq!(app.agent_state, AgentState::ToolRunning);
        let response = runtime().block_on(pending).expect("ask is dismissed");
        assert!(response.dismissed);
        assert!(response.answers.is_empty());
    }

    #[test]
    fn extension_modal_keys_work_with_editor_actions_unbound() {
        let mut app = build_prompt_key_test_app();
        let manager = crate::extensions::ExtensionManager::new();
        let (tx, mut rx) = mpsc::channel(1);
        manager.set_ui_sender(tx);
        app.extensions = Some(manager.clone());

        for (id, method, input, key, expected, cancelled) in [
            (
                "select",
                "select",
                "2",
                KeyType::Enter,
                Some(json!("b")),
                false,
            ),
            (
                "confirm",
                "confirm",
                "no",
                KeyType::Enter,
                Some(json!(false)),
                false,
            ),
            ("cancel", "confirm", "yes", KeyType::Esc, None, true),
            (
                "editor",
                "editor",
                "line one\nline two",
                KeyType::Esc,
                None,
                true,
            ),
        ] {
            let mut pending = Box::pin(
                manager.request_ui(
                    ExtensionUiRequest::new(
                        id,
                        method,
                        json!({"title": "Choose", "options": [
                            {"label": "Alpha", "value": "a"},
                            {"label": "Beta", "value": "b"}
                        ]}),
                    )
                    .with_timeout_ms(5_000),
                ),
            );
            let request = runtime().block_on(async {
                assert!(futures::poll!(pending.as_mut()).is_pending());
                rx.recv(&Cx::for_request())
                    .await
                    .expect("extension reaches UI")
            });
            app.input.set_value("parked prompt");
            let _ = app.handle_pi_message(PiMsg::ExtensionUiRequest(request));
            app.input.set_value(input);
            if method == "editor" {
                assert!(!app.handle_extension_card_navigation(&KeyMsg::from_type(KeyType::Enter)));
                assert_eq!(
                    app.input.value(),
                    input,
                    "editor Enter stays with the editor"
                );
            }
            let _ = app.update(Message::new(KeyMsg::from_type(key)));
            assert!(app.active_extension_ui.is_none(), "{id}");
            assert!(app.active_extension_ui_navigation.is_none(), "{id}");
            assert_eq!(app.input.value(), "parked prompt", "{id}");
            let response = runtime()
                .block_on(pending)
                .expect("extension request completes")
                .expect("extension receives a response");
            assert_eq!(response.value, expected, "{id}");
            assert_eq!(response.cancelled, cancelled, "{id}");
        }
    }

    #[test]
    fn prompt_navigation_does_not_consume_paste_or_modified_keys() {
        let mut app = build_prompt_key_test_app();
        let tool = crate::ask::AskTool::new(crate::ask::AskPolicy::Error);
        tool.register_channel_ui_request_for_tests("modified-keys");
        app.ask_tool = Some(tool);
        let _ = app.handle_pi_message(PiMsg::AskUiRequest(crate::ask::AskUiRequest {
            id: "modified-keys".to_string(),
            request: keyboard_ask_request(),
        }));
        for kind in [InputCardKind::Ask, InputCardKind::Extension] {
            for key_type in [
                KeyType::Up,
                KeyType::Down,
                KeyType::Space,
                KeyType::Enter,
                KeyType::Esc,
            ] {
                for paste in [false, true] {
                    let mut key = KeyMsg::from_type(key_type);
                    key.paste = paste;
                    key.alt = !paste;
                    let consumed = match kind {
                        InputCardKind::Ask => app.handle_ask_card_navigation(&key),
                        InputCardKind::Extension => app.handle_extension_card_navigation(&key),
                    };
                    assert!(
                        !consumed,
                        "modified or pasted {key_type:?} must not act on the card"
                    );
                }
            }
            for key_type in [
                KeyType::ShiftEnter,
                KeyType::CtrlEnter,
                KeyType::ShiftDown,
                KeyType::CtrlUp,
            ] {
                let key = KeyMsg::from_type(key_type);
                let consumed = match kind {
                    InputCardKind::Ask => app.handle_ask_card_navigation(&key),
                    InputCardKind::Extension => app.handle_extension_card_navigation(&key),
                };
                assert!(!consumed, "{key_type:?} belongs to editor bindings");
            }
            match kind {
                InputCardKind::Ask => {
                    let card = app.active_ask_ui.as_ref().expect("Ask remains active");
                    assert_eq!(card.selected, 0);
                    assert!(card.checked.is_empty());
                    assert!(app.dismiss_active_ask_ui());
                    let _ =
                        app.handle_pi_message(PiMsg::ExtensionUiRequest(ExtensionUiRequest::new(
                            "modified-extension",
                            "confirm",
                            json!({"title": "Approve?"}),
                        )));
                }
                InputCardKind::Extension => {
                    assert!(app.active_extension_ui.is_some());
                    assert_eq!(
                        app.active_extension_ui_navigation
                            .as_ref()
                            .unwrap()
                            .selected,
                        1
                    );
                }
            }
        }
    }

    #[test]
    fn picker_keys_do_not_navigate_confirm_or_cancel_the_underlying_ask() {
        let mut app = build_prompt_key_test_app();
        let tool = crate::ask::AskTool::new(crate::ask::AskPolicy::Error);
        tool.register_channel_ui_request_for_tests("behind-picker");
        app.ask_tool = Some(tool);
        let _ = app.handle_pi_message(PiMsg::AskUiRequest(crate::ask::AskUiRequest {
            id: "behind-picker".to_string(),
            request: keyboard_ask_request(),
        }));
        app.settings_ui = Some(SettingsUiState::new());
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Down)));
        assert_eq!(app.settings_ui.as_ref().unwrap().selected, 1);
        assert_eq!(app.active_ask_ui.as_ref().unwrap().selected, 0);
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Up)));
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Enter)));
        assert!(app.settings_ui.is_none());
        assert_eq!(app.active_ask_ui.as_ref().unwrap().question_index, 0);

        app.settings_ui = Some(SettingsUiState::new());
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Esc)));
        assert!(app.settings_ui.is_none());
        assert!(app.active_ask_ui.is_some());
        let _ = app.update(Message::new(KeyMsg::from_type(KeyType::Down)));
        assert_eq!(app.active_ask_ui.as_ref().unwrap().selected, 1);
    }

    #[cfg(unix)]
    #[test]
    fn clipboard_capture_publishes_only_successful_png_and_reaps_slow_helper() {
        use base64::Engine as _;
        use std::process::Command;
        use std::time::Duration;

        let temp = tempfile::tempdir().expect("paste directory");
        let dir = temp.path().join("sp ace's");
        std::fs::create_dir(&dir).unwrap();
        let capture = |script, timeout| {
            let mut command = Command::new("sh");
            command.args(["-c", script]);
            super::capture_clipboard_png(&mut command, &dir, timeout)
        };
        let timeout = Duration::from_secs(5);
        assert!(capture("printf 'invalid output'", timeout).is_none());
        assert!(capture(r"printf '\211PNG\r\n\032\n'; exit 1", timeout).is_none());
        assert!(capture("exec sleep 60", Duration::ZERO).is_none());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

        let expected = base64::engine::general_purpose::STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==")
            .unwrap();
        let source = temp.path().join("source.png");
        std::fs::write(&source, &expected[..expected.len() - 12]).unwrap();
        let mut command = Command::new("cat");
        command.arg(&source);
        assert!(super::capture_clipboard_png(&mut command, &dir, timeout).is_none());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

        std::fs::write(&source, &expected).unwrap();
        let path = super::capture_clipboard_png(&mut command, &dir, timeout).unwrap();
        assert_eq!(path.parent(), Some(dir.as_path()));
        assert_eq!(std::fs::read(path).unwrap(), expected);
    }

    #[cfg(windows)]
    #[test]
    fn native_powershell_transfers_a_real_png_without_touching_the_clipboard() {
        let dir = tempfile::tempdir().unwrap();
        let mut command = super::windows_powershell().expect("Windows PowerShell");
        command.arg(format!(
            "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Drawing; \
             $img = [System.Drawing.Bitmap]::new(2, 3); {}",
            super::CLIPBOARD_BITMAP_TO_PNG
        ));
        let path = super::capture_clipboard_png(
            &mut command,
            dir.path(),
            std::time::Duration::from_secs(10),
        )
        .expect("capture bitmap");
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(&bytes[12..24], b"IHDR\0\0\0\x02\0\0\0\x03");
        assert!(bytes.ends_with(b"IEND\xaeB\x60\x82"));
    }

    #[test]
    fn cycle_model_replaces_stream_options_api_key_and_headers() {
        let mut current_headers = HashMap::new();
        current_headers.insert("x-stale".to_string(), "old".to_string());
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), current_headers);

        let mut next_headers = HashMap::new();
        next_headers.insert("x-provider-header".to_string(), "next".to_string());
        let next = model_entry(
            "openrouter",
            "openai/gpt-4o-mini",
            Some("next-key"),
            next_headers,
        );

        let (mut app, mut events) =
            build_test_app_with_event_rx(current.clone(), vec![current, next]);
        {
            let mut guard = app.agent.try_lock().expect("agent lock");
            guard.stream_options_mut().api_key = Some("stale-key".to_string());
            guard
                .stream_options_mut()
                .headers
                .insert("x-stale".to_string(), "stale".to_string());
        }

        app.cycle_model(1);
        assert!(
            runtime()
                .block_on(app.settle_model_selection_for_test(&mut events))
                .is_none()
        );

        let mut guard = app.agent.try_lock().expect("agent lock");
        assert_eq!(
            guard.stream_options_mut().api_key.as_deref(),
            Some("next-key")
        );
        assert_eq!(
            guard
                .stream_options_mut()
                .headers
                .get("x-provider-header")
                .map(String::as_str),
            Some("next")
        );
        assert!(
            !guard.stream_options_mut().headers.contains_key("x-stale"),
            "cycling models must replace stale provider headers"
        );
    }

    #[test]
    fn cycle_model_clears_stale_api_key_when_next_model_has_no_key() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut next = model_entry("ollama", "llama3.2", None, HashMap::new());
        next.auth_header = false;
        let (mut app, mut events) =
            build_test_app_with_event_rx(current.clone(), vec![current, next]);
        {
            let mut guard = app.agent.try_lock().expect("agent lock");
            guard.stream_options_mut().api_key = Some("stale-key".to_string());
            guard
                .stream_options_mut()
                .headers
                .insert("x-stale".to_string(), "stale".to_string());
        }

        app.cycle_model(1);
        assert!(
            runtime()
                .block_on(app.settle_model_selection_for_test(&mut events))
                .is_none()
        );

        let mut guard = app.agent.try_lock().expect("agent lock");
        assert!(
            guard.stream_options_mut().api_key.is_none(),
            "cycling to a keyless model must clear stale API key"
        );
        assert!(
            guard.stream_options_mut().headers.is_empty(),
            "cycling to keyless model with no headers must clear stale headers"
        );
    }

    #[test]
    fn cycle_model_clamps_thinking_level_for_non_reasoning_targets() {
        let current = model_entry("openai", "gpt-5.2", Some("old-key"), HashMap::new());
        let mut next = model_entry("ollama", "llama3.2", None, HashMap::new());
        next.auth_header = false;
        next.model.reasoning = false;
        let (mut app, mut events) =
            build_test_app_with_event_rx(current.clone(), vec![current, next]);

        {
            let mut guard = app.agent.try_lock().expect("agent lock");
            guard.stream_options_mut().thinking_level = Some(crate::model::ThinkingLevel::High);
        }
        {
            let mut guard = app.session.try_lock().expect("session lock");
            guard.header.thinking_level = Some(crate::model::ThinkingLevel::High.to_string());
        }

        app.cycle_model(1);
        assert!(
            runtime()
                .block_on(app.settle_model_selection_for_test(&mut events))
                .is_none()
        );

        let mut agent_guard = app.agent.try_lock().expect("agent lock");
        assert_eq!(
            agent_guard.stream_options_mut().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );
        drop(agent_guard);

        let session_guard = app.session.try_lock().expect("session lock");
        assert_eq!(
            session_guard.header.thinking_level.as_deref(),
            Some("off"),
            "session thinking level should clamp alongside the active model"
        );
    }

    #[test]
    fn slash_model_allows_switch_to_keyless_provider_without_api_key() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut keyless = model_entry("ollama", "llama3.2", None, HashMap::new());
        keyless.auth_header = false;
        let (mut app, mut events) =
            build_test_app_with_event_rx(current.clone(), vec![current, keyless]);
        {
            let mut guard = app.agent.try_lock().expect("agent lock");
            guard.stream_options_mut().api_key = Some("old-key".to_string());
        }

        let _ = app.handle_slash_command(SlashCommand::Model, "ollama/llama3.2");
        assert!(
            runtime()
                .block_on(app.settle_model_selection_for_test(&mut events))
                .is_none()
        );

        assert_eq!(app.model, "ollama/llama3.2");
        let mut guard = app.agent.try_lock().expect("agent lock");
        assert!(
            guard.stream_options_mut().api_key.is_none(),
            "keyless model switch must not keep stale API key"
        );
    }

    #[test]
    fn slash_model_rejects_missing_credentials_for_required_provider() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut requires_creds = model_entry("acme-remote", "cloud-model", None, HashMap::new());
        requires_creds.auth_header = true;
        let mut app = build_test_app(current.clone(), vec![current, requires_creds]);

        let _ = app.handle_slash_command(SlashCommand::Model, "acme-remote/cloud-model");

        assert_eq!(app.model, "openai/gpt-4o-mini");
        assert!(
            app.status_message
                .as_deref()
                .is_some_and(|msg| msg.contains("Missing credentials for provider acme-remote")),
            "switch should fail fast when selected provider still lacks credentials"
        );
    }

    #[test]
    fn slash_model_treats_blank_inline_key_as_missing_credentials() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut blank_key = model_entry("acme-remote", "cloud-model", Some("   "), HashMap::new());
        blank_key.auth_header = true;
        let mut app = build_test_app(current.clone(), vec![current, blank_key]);

        let _ = app.handle_slash_command(SlashCommand::Model, "acme-remote/cloud-model");

        assert_eq!(app.model, "openai/gpt-4o-mini");
        assert!(
            app.status_message
                .as_deref()
                .is_some_and(|msg| msg.contains("Missing credentials for provider acme-remote")),
            "blank inline keys must not bypass credential checks"
        );
    }

    #[test]
    fn slash_thinking_clamps_and_avoids_duplicate_history_for_non_reasoning_models() {
        let mut current = model_entry("ollama", "llama3.2", None, HashMap::new());
        current.auth_header = false;
        current.model.reasoning = false;
        let provider = crate::providers::create_provider(&current, None).expect("provider");
        let (mut app, mut events) = build_test_app_with_event_rx(current.clone(), vec![current]);
        app.agent.try_lock().unwrap().set_provider(provider);
        app.session.try_lock().unwrap().set_model_header(
            Some(app.model_entry.model.provider.clone()),
            Some(app.model_entry.model.id.clone()),
            None,
        );

        for _ in 0..2 {
            let _ = app.handle_slash_command(SlashCommand::Thinking, "high");
            assert!(
                runtime()
                    .block_on(app.settle_model_selection_for_test(&mut events))
                    .is_none()
            );
        }

        let agent_guard = app.agent.try_lock().expect("agent lock");
        assert_eq!(
            agent_guard.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );
        drop(agent_guard);

        let session_guard = app.session.try_lock().expect("session lock");
        assert_eq!(session_guard.header.thinking_level.as_deref(), Some("off"));
        let thinking_changes = session_guard
            .entries_for_current_path()
            .iter()
            .filter(|entry| matches!(entry, crate::session::SessionEntry::ThinkingLevelChange(_)))
            .count();
        assert_eq!(
            thinking_changes, 1,
            "reapplying the same effective thinking level should not add duplicate history"
        );
    }

    #[test]
    fn cycle_thinking_level_action_updates_runtime_and_session_state() {
        let current = model_entry("openai", "gpt-5.2", Some("old-key"), HashMap::new());
        let provider = crate::providers::create_provider(&current, None).expect("provider");
        let (mut app, mut events) = build_test_app_with_event_rx(current.clone(), vec![current]);
        app.agent.try_lock().unwrap().set_provider(provider);
        app.session.try_lock().unwrap().set_model_header(
            Some(app.model_entry.model.provider.clone()),
            Some(app.model_entry.model.id.clone()),
            None,
        );

        app.handle_action(
            AppAction::CycleThinkingLevel,
            &KeyMsg::from_type(KeyType::ShiftTab),
        );
        assert!(
            runtime()
                .block_on(app.settle_model_selection_for_test(&mut events))
                .is_none()
        );

        let agent_guard = app.agent.try_lock().expect("agent lock");
        assert_eq!(
            agent_guard.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Minimal)
        );
        drop(agent_guard);

        let session_guard = app.session.try_lock().expect("session lock");
        assert_eq!(
            session_guard.header.thinking_level.as_deref(),
            Some("minimal")
        );
        let thinking_changes = session_guard
            .entries_for_current_path()
            .iter()
            .filter(|entry| matches!(entry, crate::session::SessionEntry::ThinkingLevelChange(_)))
            .count();
        assert_eq!(thinking_changes, 1);
        drop(session_guard);

        assert_eq!(
            app.status_message.as_deref(),
            Some("Thinking level: minimal")
        );
    }

    #[test]
    fn cycle_thinking_level_action_reports_unsupported_models() {
        let mut current = model_entry("ollama", "llama3.2", None, HashMap::new());
        current.auth_header = false;
        current.model.reasoning = false;
        let mut app = build_test_app(current.clone(), vec![current]);

        app.handle_action(
            AppAction::CycleThinkingLevel,
            &KeyMsg::from_type(KeyType::ShiftTab),
        );

        let agent_guard = app.agent.try_lock().expect("agent lock");
        assert_eq!(agent_guard.stream_options().thinking_level, None);
        drop(agent_guard);

        let session_guard = app.session.try_lock().expect("session lock");
        assert_eq!(session_guard.header.thinking_level, None);
        let thinking_changes = session_guard
            .entries_for_current_path()
            .iter()
            .filter(|entry| matches!(entry, crate::session::SessionEntry::ThinkingLevelChange(_)))
            .count();
        assert_eq!(thinking_changes, 0);
        drop(session_guard);

        assert_eq!(
            app.status_message.as_deref(),
            Some("Current model does not support thinking")
        );
    }

    #[test]
    fn fixed_reasoning_controls_preserve_state_and_display_always_on() {
        let mut current = model_entry("morse", "amazon/ergo-1.0", Some("test-key"), HashMap::new());
        current.compat = Some(
            serde_json::from_value(serde_json::json!({
                "supportsReasoningEffort": false,
                "reasoningRequired": true,
                "thinkingLevelMap": {
                    "off": null, "minimal": null, "low": null, "medium": null,
                    "high": null, "xhigh": null, "max": null
                }
            }))
            .expect("fixed reasoning compatibility"),
        );
        let provider = crate::providers::create_provider(&current, None).expect("provider");
        let mut app = build_test_app(current.clone(), vec![current.clone()]);
        {
            let mut agent = app.agent.try_lock().expect("agent");
            agent.set_provider(provider);
            agent.handle.session_mut().set_model_registry(
                crate::models::ModelRegistry::from_entries_for_tests(vec![current]),
            );
            agent.stream_options_mut().thinking_level = Some(crate::model::ThinkingLevel::Off);
        }
        app.session.try_lock().expect("session").set_model_header(
            Some("morse".to_string()),
            Some("amazon/ergo-1.0".to_string()),
            Some("off".to_string()),
        );
        let before_entries = app.session.try_lock().expect("session").entries.len();

        app.input.set_value("/thinking");
        let _ = app.handle_slash_command(SlashCommand::Thinking, "");
        assert_eq!(
            app.status_message.as_deref(),
            Some("Thinking level: fixed (always on)")
        );
        for level in ["off", "high", "max"] {
            let command = format!("/thinking {level}");
            app.input.set_value(&command);
            let _ = app.handle_slash_command(SlashCommand::Thinking, level);
            assert!(app.model_selection.is_none(), "fixed effort must not start a save");
            assert_eq!(app.input.value(), command);
            assert_eq!(
                app.status_message.as_deref(),
                Some("This model uses fixed reasoning (always on); its effort cannot be changed")
            );
        }
        app.handle_action(
            AppAction::CycleThinkingLevel,
            &KeyMsg::from_type(KeyType::ShiftTab),
        );
        assert_eq!(
            app.status_message.as_deref(),
            Some("This model uses fixed reasoning (always on); its effort cannot be changed")
        );
        assert_eq!(
            app.agent.try_lock().expect("agent").stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );
        {
            let session = app.session.try_lock().expect("session");
            assert_eq!(session.entries.len(), before_entries);
            assert_eq!(session.header.thinking_level.as_deref(), Some("off"));
            assert!(app.format_session_info(&session).contains("thinking: fixed (always on)"));
            // A busy session must not turn the mandatory-reasoning badge into Off.
            let input = app.render_input();
            assert!(input.contains("[thinking: fixed]"), "{input}");
            assert!(!input.contains("[thinking: off]"), "{input}");
        }

        app.input.set_value("/new");
        let _ = app.handle_slash_command(SlashCommand::New, "");
        assert!(
            app.status_message.as_deref().is_some_and(|status| {
                status.contains("Thinking level: fixed (always on)")
            }),
            "{:?}",
            app.status_message
        );
        assert_eq!(
            app.session.try_lock().expect("new session").header.thinking_level.as_deref(),
            Some("off"),
            "the internal no-effort sentinel must not be presented as disabled reasoning"
        );
    }

    #[test]
    fn cycle_thinking_level_action_does_not_persist_without_agent_lock() {
        let current = model_entry("openai", "gpt-5.2", Some("old-key"), HashMap::new());
        let mut app = build_test_app(current.clone(), vec![current]);
        let agent = Arc::clone(&app.agent);
        let _agent_guard = agent.try_lock().expect("agent lock");

        app.handle_action(
            AppAction::CycleThinkingLevel,
            &KeyMsg::from_type(KeyType::ShiftTab),
        );

        let session_guard = app.session.try_lock().expect("session lock");
        assert_eq!(session_guard.header.thinking_level, None);
        let thinking_changes = session_guard
            .entries_for_current_path()
            .iter()
            .filter(|entry| matches!(entry, crate::session::SessionEntry::ThinkingLevelChange(_)))
            .count();
        assert_eq!(thinking_changes, 0);
        drop(session_guard);

        assert_eq!(app.status_message.as_deref(), Some("Agent busy; try again"));
    }

    #[test]
    fn cycle_thinking_level_action_is_consumed_by_app() {
        let current = model_entry("openai", "gpt-5.2", Some("old-key"), HashMap::new());
        let app = build_test_app(current.clone(), vec![current]);

        assert!(app.should_consume_action(AppAction::CycleThinkingLevel));
    }

    #[test]
    fn double_escape_action_none_does_not_arm_or_trigger() {
        let current = model_entry("openai", "gpt-5.2", Some("old-key"), HashMap::new());
        let mut app = build_test_app(current.clone(), vec![current]);
        app.config.double_escape_action = Some("none".to_string());

        let (triggered, cmd) = app.handle_double_escape_action();
        assert!(!triggered);
        assert!(cmd.is_none());
        assert!(app.last_escape_time.is_none());

        let (triggered_again, cmd_again) = app.handle_double_escape_action();
        assert!(!triggered_again);
        assert!(cmd_again.is_none());
        assert!(app.last_escape_time.is_none());
    }

    #[test]
    fn session_header_sync_updates_runtime_model_and_clamps_thinking() {
        let current = model_entry("openai", "gpt-5.2", Some("old-key"), HashMap::new());
        let mut next_headers = HashMap::new();
        next_headers.insert("x-provider-header".to_string(), "next".to_string());
        let mut next = model_entry("acme-local", "plain-model", None, next_headers.clone());
        next.auth_header = false;
        next.model.reasoning = false;
        let mut app = build_test_app(current.clone(), vec![current, next.clone()]);

        {
            let mut guard = app.agent.try_lock().expect("agent lock");
            guard.stream_options_mut().api_key = Some("stale-key".to_string());
            let _ = guard
                .stream_options_mut()
                .headers
                .insert("x-stale".to_string(), "old".to_string());
            guard.stream_options_mut().thinking_level = Some(crate::model::ThinkingLevel::High);
        }
        {
            let mut guard = app.session.try_lock().expect("session lock");
            guard.header.provider = Some(next.model.provider.clone());
            guard.header.model_id = Some(next.model.id);
            guard.header.thinking_level = Some(crate::model::ThinkingLevel::High.to_string());
        }

        app.sync_runtime_selection_from_session_header()
            .expect("sync runtime selection");

        let agent_guard = app.agent.try_lock().expect("agent lock");
        assert_eq!(agent_guard.provider().name(), "acme-local");
        assert_eq!(agent_guard.provider().model_id(), "plain-model");
        assert_eq!(agent_guard.stream_options().api_key, None);
        assert_eq!(agent_guard.stream_options().headers, next_headers);
        assert_eq!(
            agent_guard.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );
        drop(agent_guard);

        assert_eq!(app.model, "acme-local/plain-model");
        assert_eq!(app.model_entry.model.provider, "acme-local");
        assert_eq!(app.model_entry.model.id, "plain-model");
        let shared_guard = app.model_entry_shared.lock().expect("shared model lock");
        assert_eq!(shared_guard.model.provider, "acme-local");
        assert_eq!(shared_guard.model.id, "plain-model");
        drop(shared_guard);

        let session_guard = app.session.try_lock().expect("session lock");
        assert_eq!(session_guard.header.thinking_level.as_deref(), Some("off"));
        let thinking_changes = session_guard
            .entries_for_current_path()
            .iter()
            .filter(|entry| matches!(entry, crate::session::SessionEntry::ThinkingLevelChange(_)))
            .count();
        assert_eq!(thinking_changes, 1);
    }

    #[test]
    fn session_header_sync_rejects_missing_credentials_without_switching() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut requires_creds = model_entry("acme-remote", "cloud-model", None, HashMap::new());
        requires_creds.auth_header = true;
        let mut app = build_test_app(current.clone(), vec![current, requires_creds]);

        {
            let mut guard = app.session.try_lock().expect("session lock");
            guard.header.provider = Some("acme-remote".to_string());
            guard.header.model_id = Some("cloud-model".to_string());
        }

        let err = app
            .sync_runtime_selection_from_session_header()
            .expect_err("missing credentials should fail closed");
        assert_eq!(
            err,
            "Missing credentials for provider acme-remote. Run /login acme-remote."
        );
        assert_eq!(app.model, "openai/gpt-4o-mini");
        assert_eq!(app.model_entry.model.provider, "openai");
        assert_eq!(app.model_entry.model.id, "gpt-4o-mini");
    }

    #[test]
    fn session_header_sync_ignores_incomplete_model_header_and_keeps_current_runtime() {
        let mut current = model_entry("acme-local", "plain-model", None, HashMap::new());
        current.auth_header = false;
        current.model.reasoning = false;
        let mut app = build_test_app(current.clone(), vec![current]);

        {
            let mut guard = app.agent.try_lock().expect("agent lock");
            guard.stream_options_mut().thinking_level = Some(crate::model::ThinkingLevel::High);
        }
        {
            let mut guard = app.session.try_lock().expect("session lock");
            guard.header.provider = Some("partial-provider".to_string());
            guard.header.model_id = None;
            guard.header.thinking_level = Some(crate::model::ThinkingLevel::High.to_string());
        }

        app.sync_runtime_selection_from_session_header()
            .expect("incomplete headers should not block runtime sync");

        let agent_guard = app.agent.try_lock().expect("agent lock");
        assert_eq!(agent_guard.provider().name(), "acme-local");
        assert_eq!(agent_guard.provider().model_id(), "plain-model");
        assert_eq!(
            agent_guard.stream_options().thinking_level,
            Some(crate::model::ThinkingLevel::Off)
        );
        drop(agent_guard);

        assert_eq!(app.model, "acme-local/plain-model");
        assert_eq!(app.model_entry.model.provider, "acme-local");
        assert_eq!(app.model_entry.model.id, "plain-model");

        let session_guard = app.session.try_lock().expect("session lock");
        assert_eq!(
            session_guard.header.provider.as_deref(),
            Some("partial-provider")
        );
        assert_eq!(session_guard.header.model_id, None);
        assert_eq!(session_guard.header.thinking_level.as_deref(), Some("off"));
    }

    #[test]
    fn custom_extension_key_handler_queues_rune_input_when_active() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut app = build_test_app(current.clone(), vec![current]);
        app.extension_custom_active = true;

        let consumed = app.handle_custom_extension_key(&KeyMsg::from_char('w'));
        assert!(consumed, "custom overlay should consume key input");
        assert_eq!(
            app.extension_custom_key_queue.pop_front().as_deref(),
            Some("w")
        );
    }

    #[test]
    fn custom_extension_key_handler_preserves_ctrl_c_for_global_exit() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut app = build_test_app(current.clone(), vec![current]);
        app.extension_custom_active = true;

        let consumed = app.handle_custom_extension_key(&KeyMsg::from_type(KeyType::CtrlC));
        assert!(
            !consumed,
            "Ctrl+C should remain available for normal global handling"
        );
        assert!(app.extension_custom_key_queue.is_empty());
    }

    #[test]
    fn capability_actions_return_explicit_one_shot_and_persistent_scope() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let mut app = build_test_app(current.clone(), vec![current]);
        let manager = crate::extensions::ExtensionManager::new();
        let (ui_tx, mut ui_rx) = asupersync::channel::mpsc::channel(2);
        manager.set_ui_sender(ui_tx);
        app.extensions = Some(manager.clone());

        let mut run_action = |app: &mut PiApp, persistent: bool| {
            let request_id = if persistent {
                "scope-always"
            } else {
                "scope-once"
            };
            let mut attempt = Box::pin(
                manager.request_ui(
                    ExtensionUiRequest::new_capability_prompt(
                        request_id,
                        "scope-extension",
                        "exec",
                        serde_json::json!({"message": "Scope?"}),
                    )
                    .with_timeout_ms(50),
                ),
            );
            let delivered = runtime().block_on(async {
                assert!(futures::poll!(attempt.as_mut()).is_pending());
                let cx = Cx::for_request();
                ui_rx.recv(&cx).await.expect("capability prompt reaches UI")
            });
            let _ = app.handle_pi_message(PiMsg::ExtensionUiRequest(delivered));
            if persistent {
                let _ = app.handle_capability_prompt_key(&KeyMsg::from_type(KeyType::Right));
            }
            let _ = app.handle_capability_prompt_key(&KeyMsg::from_type(KeyType::Enter));
            runtime()
                .block_on(attempt)
                .expect("capability action responds")
                .expect("confirm response")
        };

        let once = run_action(&mut app, false);
        assert_eq!(
            once.value,
            Some(serde_json::json!({
                "allow": true,
                "persist": false,
                "remember": false,
            }))
        );
        let always = run_action(&mut app, true);
        assert_eq!(
            always.value,
            Some(serde_json::json!({
                "allow": true,
                "persist": true,
                "remember": true,
            }))
        );
    }

    #[test]
    fn quit_cmd_schedules_shutdown_when_event_queue_is_full() {
        let current = model_entry("openai", "gpt-4o-mini", Some("old-key"), HashMap::new());
        let (mut app, mut event_rx) = build_test_app_with_event_rx(current.clone(), vec![current]);
        let manager = crate::extensions::ExtensionManager::new();
        let (ui_tx, _ui_rx) = asupersync::channel::mpsc::channel(1);
        manager.set_ui_sender(ui_tx);
        app.extensions = Some(manager.clone());

        let ask_tool = crate::ask::AskTool::new(crate::ask::AskPolicy::Recommended);
        let (ask_tx, mut ask_rx) = asupersync::channel::mpsc::channel(1);
        ask_tool.install_channel_ui(ask_tx);
        let mut ask_execution = Box::pin(ask_tool.execute(
            "quit-ask-call",
            serde_json::json!({
                // validate_request requires MIN_OPTIONS (2) choices per question.
                "questions": [{"question": "Quit?", "options": [{"label": "Yes"}, {"label": "No"}]}]
            }),
            None,
        ));
        let ask_request = runtime().block_on(async {
            assert!(futures::poll!(ask_execution.as_mut()).is_pending());
            let cx = Cx::for_request();
            ask_rx.recv(&cx).await.expect("ask request reaches UI")
        });
        app.ask_tool = Some(ask_tool.clone());
        let _ = app.handle_pi_message(PiMsg::AskUiRequest(ask_request));
        assert!(app.active_ask_ui.is_some());
        let _ = app.handle_pi_message(PiMsg::ExtensionUiRequest(ExtensionUiRequest::new(
            "quit-generic-card",
            "confirm",
            serde_json::json!({"title": "Generic"}),
        )));
        let capability_wake = app
            .handle_pi_message(PiMsg::ExtensionUiRequest(
                ExtensionUiRequest::new_capability_prompt(
                    "quit-capability-card",
                    "fixture",
                    "exec",
                    serde_json::json!({
                        "extension_id": "fixture",
                        "capability": "exec",
                        "message": "Capability",
                    }),
                )
                .with_timeout_ms(30_000),
            ))
            .expect("bounded capability prompt schedules a timer");
        assert_eq!(app.extension_ui_queue.len(), 1);
        assert!(app.capability_prompt.is_some());
        app.event_tx
            .try_send(PiMsg::System("busy".to_string()))
            .expect("fill bounded event channel");

        let _ = app.quit_cmd();

        let (first, second) = runtime().block_on(async {
            let cx = asupersync::Cx::for_request();
            let first = event_rx.recv(&cx).await.expect("first queued message");
            let second = event_rx.recv(&cx).await.expect("shutdown message");
            (first, second)
        });

        assert!(matches!(first, PiMsg::System(text) if text == "busy"));
        assert!(matches!(second, PiMsg::UiShutdown));
        assert!(app.active_ask_ui.is_none());
        assert!(app.ask_ui_queue.is_empty());
        assert!(app.active_extension_ui.is_none());
        assert!(app.extension_ui_queue.is_empty());
        assert!(app.capability_prompt.is_none());
        assert!(app.capability_prompt_queue.is_empty());
        assert!(
            capability_wake.execute().is_none(),
            "quit must interrupt the outstanding capability timer"
        );
        let ask_error = runtime()
            .block_on(ask_execution)
            .expect_err("quit must dismiss the active Ask waiter");
        assert!(ask_error.to_string().contains("dismissed"), "{ask_error}");
        let late_request = runtime().block_on(manager.request_ui(ExtensionUiRequest::new(
            "after-quit",
            "notify",
            serde_json::json!({"message": "too late"}),
        )));
        let error = late_request.expect_err("quit must terminally close the manager UI sender");
        assert!(
            error.to_string().contains("sender not configured"),
            "{error}"
        );
    }
}
