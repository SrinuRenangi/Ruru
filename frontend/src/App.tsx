import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Loader2 } from "lucide-react";
import { ChatInput } from "./components/ChatInput";
import { ChatMessages } from "./components/ChatMessages";
import { CognitiveProfileModal } from "./components/CognitiveProfileModal";
import { EmptyState } from "./components/EmptyState";
import { HeaderBar } from "./components/HeaderBar";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import {
  deleteConversation,
  fetchAppSettings,
  fetchConversationDetail,
  fetchConversations,
  fetchHealth,
  fetchOllamaStatus,
  fetchSearchStatus,
  resetAppSettings,
  streamAgentChat,
  submitProfileFeedback,
  updateAppSettings,
} from "./services/api";
import type {
  AppSettings,
  AppSettingsPatch,
  ChatMessage,
  ChatSession,
  ConversationSummary,
  FeedbackType,
  HealthResponse,
  OllamaStatus,
  PersistedMessage,
  SearchProviderStatus,
  ToolActivityItem,
} from "./types/chat";

function createDraftSession(): ChatSession {
  return {
    id: crypto.randomUUID(),
    title: "New Chat",
    messages: [],
    createdAt: new Date().toISOString(),
    isPersisted: false,
  };
}

function summarizeTitle(text: string): string {
  const cleaned = text.trim().replace(/\s+/g, " ");
  if (cleaned.length <= 48) return cleaned;
  return `${cleaned.slice(0, 48).trimEnd()}...`;
}

function mapSummaryToSession(summary: ConversationSummary): ChatSession {
  return {
    id: summary.id,
    title: summary.title,
    messages: [],
    createdAt: summary.created_at,
    updatedAt: summary.updated_at,
    lastMessageAt: summary.last_message_at,
    messageCount: summary.message_count,
    isPersisted: true,
  };
}

function mapPersistedMessage(msg: PersistedMessage): ChatMessage {
  return {
    id: msg.id,
    role: msg.role,
    content: msg.content,
    createdAt: msg.created_at,
    status: msg.status,
    isStreaming: false,
    toolActivities: msg.tool_activities ?? [],
    sources: msg.citations ?? [],
    failedSources: msg.failed_sources ?? [],
    verificationStatus: msg.verification_status ?? null,
    researchCounts: msg.counts ?? null,
    weatherWidget: msg.weather_widget ?? null,
    error: msg.error ?? undefined,
  };
}

export function App() {
  const [sessions, setSessions] = useState<ChatSession[]>(() => [createDraftSession()]);
  const [activeSessionId, setActiveSessionId] = useState<string>(() => "");
  const [inputValue, setInputValue] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [isLoadingConversations, setIsLoadingConversations] = useState(true);
  const [isLoadingMessages, setIsLoadingMessages] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);

  const [backendReachable, setBackendReachable] = useState(true);
  const [healthStatus, setHealthStatus] = useState<HealthResponse | null>(null);
  const [appSettings, setAppSettings] = useState<AppSettings | null>(null);
  const [ollamaStatus, setOllamaStatus] = useState<OllamaStatus | null>(null);
  const [searchStatus, setSearchStatus] = useState<SearchProviderStatus | null>(null);
  const [isCheckingStatus, setIsCheckingStatus] = useState(true);
  const [statusError, setStatusError] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);
  const activeSessionIdRef = useRef<string>("");
  const isStreamingRef = useRef<boolean>(false);

  useEffect(() => {
    activeSessionIdRef.current = activeSessionId;
  }, [activeSessionId]);

  useEffect(() => {
    isStreamingRef.current = isStreaming;
  }, [isStreaming]);

  const currentSession = useMemo(() => {
    return sessions.find((s) => s.id === activeSessionId) ?? sessions[0];
  }, [sessions, activeSessionId]);

  useEffect(() => {
    if (!activeSessionId && sessions.length > 0) {
      setActiveSessionId(sessions[0].id);
    }
  }, [activeSessionId, sessions]);

  const loadConversationsList = useCallback(async () => {
    setIsLoadingConversations(true);
    try {
      const list = await fetchConversations();
      setSessions((prev) => {
        const mapped = list.map((summary) => {
          const existing = prev.find((s) => s.id === summary.id);
          return {
            ...mapSummaryToSession(summary),
            messages: existing?.messages ?? [],
          };
        });

        // Never drop the currently active session or any in-flight/draft session
        const activeId = activeSessionIdRef.current;
        const preservedLocals = prev.filter(
          (s) =>
            !mapped.some((m) => m.id === s.id) &&
            (s.id === activeId || !s.isPersisted || s.messages.length > 0)
        );

        const combined = [...preservedLocals, ...mapped];
        return combined.length > 0 ? combined : [createDraftSession()];
      });
    } catch {
      // Backend offline handled by status check
    } finally {
      setIsLoadingConversations(false);
    }
  }, []);

  const checkEnvironmentStatus = useCallback(async (verifySearchLive = false) => {
    setIsCheckingStatus(true);
    setStatusError(null);
    try {
      const [healthRes, ollamaRes, searchRes, settingsRes] = await Promise.all([
        fetchHealth(),
        fetchOllamaStatus(),
        fetchSearchStatus(verifySearchLive).catch(() => null),
        fetchAppSettings().catch(() => null),
      ]);

      setBackendReachable(true);
      setHealthStatus(healthRes);
      setOllamaStatus(ollamaRes);
      setSearchStatus(searchRes);
      if (settingsRes) {
        setAppSettings(settingsRes);
      }

      if (!ollamaRes.connected || !ollamaRes.model_available) {
        setStatusError(ollamaRes.error);
      } else if (
        searchRes &&
        !searchRes.available &&
        searchRes.status !== "missing_configuration"
      ) {
        setStatusError(searchRes.message);
      }
    } catch (err) {
      setBackendReachable(false);
      setHealthStatus(null);
      setOllamaStatus(null);
      setSearchStatus(null);
      setStatusError(
        err instanceof Error
          ? `Cannot reach FastAPI backend: ${err.message}`
          : "Cannot reach the Ruru backend server."
      );
    } finally {
      setIsCheckingStatus(false);
    }
  }, []);

  useEffect(() => {
    void checkEnvironmentStatus(false);
    void loadConversationsList();
    const intervalId = window.setInterval(() => {
      if (!isStreamingRef.current && document.visibilityState === "visible") {
        void checkEnvironmentStatus(false);
      }
    }, 30000);
    return () => window.clearInterval(intervalId);
  }, [checkEnvironmentStatus, loadConversationsList]);

  const isReady = Boolean(
    backendReachable && ollamaStatus?.connected && ollamaStatus?.model_available
  );
  const configuredModel = ollamaStatus?.configured_model || "qwen3.5:4b";

  const handleSelectSession = async (conversationId: string) => {
    if (isStreaming) return;
    setActiveSessionId(conversationId);
    const target = sessions.find((s) => s.id === conversationId);
    if (!target || target.isPersisted === false) {
      return;
    }

    setIsLoadingMessages(true);
    try {
      const detail = await fetchConversationDetail(conversationId);
      const restoredMessages = detail.messages.map(mapPersistedMessage);
      setSessions((prev) =>
        prev.map((s) =>
          s.id === conversationId
            ? {
                ...s,
                title: detail.title,
                updatedAt: detail.updated_at,
                lastMessageAt: detail.last_message_at,
                messages: restoredMessages,
                isPersisted: true,
              }
            : s
        )
      );
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : "Failed to load saved conversation."
      );
    } finally {
      setIsLoadingMessages(false);
    }
  };

  const handleDeleteSession = async (conversationId: string) => {
    if (isStreaming && activeSessionId === conversationId) {
      abortControllerRef.current?.abort();
      setIsStreaming(false);
    }
    try {
      await deleteConversation(conversationId);
      setSessions((prev) => {
        const remaining = prev.filter((s) => s.id !== conversationId);
        if (remaining.length === 0) {
          const fresh = createDraftSession();
          setActiveSessionId(fresh.id);
          return [fresh];
        }
        if (activeSessionId === conversationId) {
          const next = remaining[0];
          setActiveSessionId(next.id);
          if (next.isPersisted && next.messages.length === 0) {
            void handleSelectSession(next.id);
          }
        }
        return remaining;
      });
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : "Failed to delete conversation."
      );
    }
  };

  const handleNewChat = () => {
    if (isStreaming) {
      abortControllerRef.current?.abort();
      setIsStreaming(false);
    }
    if (currentSession && !currentSession.isPersisted && currentSession.messages.length === 0) {
      setSidebarOpen(false);
      return;
    }
    const existingEmptyDraft = sessions.find(
      (s) => !s.isPersisted && s.messages.length === 0
    );
    if (existingEmptyDraft) {
      setActiveSessionId(existingEmptyDraft.id);
      setInputValue("");
      setSidebarOpen(false);
      return;
    }
    const fresh = createDraftSession();
    setSessions((prev) => [fresh, ...prev]);
    setActiveSessionId(fresh.id);
    setInputValue("");
    setSidebarOpen(false);
  };

  const handleStopStreaming = () => {
    abortControllerRef.current?.abort();
  };

  const handleSaveSettings = async (patch: AppSettingsPatch) => {
    const updated = await updateAppSettings(patch);
    setAppSettings(updated);
  };

  const handleResetSettings = async () => {
    const reset = await resetAppSettings();
    setAppSettings(reset);
  };

  const sendPrompt = async (promptText: string, baseMessages?: ChatMessage[]) => {
    const trimmed = promptText.trim();
    if (!trimmed || isStreaming || !currentSession) return;

    const targetSessionId = currentSession.id;
    activeSessionIdRef.current = targetSessionId;
    setActiveSessionId(targetSessionId);
    const historySource = baseMessages ?? currentSession.messages;
    const requestId = crypto.randomUUID();

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmed,
      createdAt: new Date().toISOString(),
      status: "completed",
    };

    const assistantMsgId = crypto.randomUUID();
    const assistantMsg: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      createdAt: new Date().toISOString(),
      status: "streaming",
      isStreaming: true,
      agentStatus: "Understanding your request...",
      toolActivities: [],
      sources: [],
    };

    const updatedHistory = [...historySource, userMsg];

    setSessions((prev) =>
      prev.map((session) => {
        if (session.id !== targetSessionId) return session;
        return {
          ...session,
          isPersisted: true,
          updatedAt: new Date().toISOString(),
          lastMessageAt: new Date().toISOString(),
          title:
            session.messages.length === 0 || session.title === "New Chat"
              ? summarizeTitle(trimmed)
              : session.title,
          messages: [...updatedHistory, assistantMsg],
        };
      })
    );

    if (!baseMessages) {
      setInputValue("");
    }
    isStreamingRef.current = true;
    setIsStreaming(true);

    const updateAssistantMessage = (updater: (msg: ChatMessage) => ChatMessage) => {
      setSessions((prev) =>
        prev.map((session) => {
          if (session.id !== targetSessionId) return session;
          return {
            ...session,
            messages: session.messages.map((msg) =>
              msg.id === assistantMsgId ? updater(msg) : msg
            ),
          };
        })
      );
    };

    const controller = new AbortController();
    abortControllerRef.current = controller;
    let receivedTerminalEvent = false;

    try {
      await streamAgentChat({
        conversationId: targetSessionId,
        message: trimmed,
        requestId,
        model: configuredModel,
        signal: controller.signal,
        onEvent: (event) => {
          if (event.type === "status") {
            updateAssistantMessage((msg) => ({
              ...msg,
              agentStatus: event.message,
            }));
          } else if (event.type === "tool_call") {
            const newItem: ToolActivityItem = {
              callId: event.call_id,
              toolName: event.tool_name,
              arguments: event.arguments,
              status: "running",
            };
            updateAssistantMessage((msg) => ({
              ...msg,
              toolActivities: [...(msg.toolActivities ?? []), newItem],
            }));
          } else if (event.type === "tool_result") {
            updateAssistantMessage((msg) => ({
              ...msg,
              toolActivities: (msg.toolActivities ?? []).map((item) =>
                item.callId === event.call_id
                  ? {
                      ...item,
                      status: event.success ? "success" : "error",
                      output: event.output,
                      error: event.error,
                      durationMs: event.duration_ms,
                    }
                  : item
              ),
            }));
          } else if (event.type === "token") {
            updateAssistantMessage((msg) => ({
              ...msg,
              agentStatus: undefined,
              content: msg.content + event.content,
            }));
          } else if (event.type === "replace_content") {
            updateAssistantMessage((msg) => ({
              ...msg,
              content: event.content,
            }));
          } else if (event.type === "sources") {
            updateAssistantMessage((msg) => ({
              ...msg,
              sources: event.citations,
              failedSources: event.failed_sources ?? [],
              verificationStatus: event.verification_status ?? null,
              researchCounts: event.counts ?? null,
              weatherWidget: event.weather_widget ?? msg.weatherWidget ?? null,
            }));
          } else if (event.type === "error") {
            receivedTerminalEvent = true;
            updateAssistantMessage((msg) => ({
              ...msg,
              status: "failed",
              isStreaming: false,
              agentStatus: undefined,
              error: event.error,
            }));
          } else if (event.type === "done") {
            receivedTerminalEvent = true;
            updateAssistantMessage((msg) => ({
              ...msg,
              id: event.message_id || msg.id,
              status: "completed",
              isStreaming: false,
              agentStatus: undefined,
            }));
          }
        },
      });

      if (!receivedTerminalEvent) {
        updateAssistantMessage((msg) => ({
          ...msg,
          status: msg.status === "failed" ? "failed" : "interrupted",
          isStreaming: false,
          agentStatus: undefined,
          error:
            msg.error ??
            "Stream ended unexpectedly before completion. Any partial response was preserved.",
        }));
      }
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === "AbortError";
      updateAssistantMessage((msg) => {
        if (isAbort) {
          return {
            ...msg,
            status: "interrupted",
            isStreaming: false,
            agentStatus: undefined,
            content: msg.content || "_Generation stopped._",
          };
        }
        return {
          ...msg,
          status: "failed",
          isStreaming: false,
          agentStatus: undefined,
          error:
            err instanceof Error
              ? err.message
              : "Failed to receive response from the local agent.",
        };
      });
      if (!isAbort) {
        void checkEnvironmentStatus(false);
      }
    } finally {
      abortControllerRef.current = null;
      isStreamingRef.current = false;
      setIsStreaming(false);
      void loadConversationsList();
    }
  };

  const handleRetryLast = () => {
    if (!currentSession || isStreaming) return;
    const msgs = currentSession.messages;
    if (msgs.length < 2) return;
    const last = msgs[msgs.length - 1];
    const prevUser = msgs[msgs.length - 2];
    if (last.role !== "assistant" || prevUser.role !== "user") return;
    const baseHistory = msgs.slice(0, -2);
    void sendPrompt(prevUser.content, baseHistory);
  };

  const handleMessageFeedback = async (messageId: string, feedbackType: FeedbackType) => {
    if (!currentSession) return;
    await submitProfileFeedback({
      feedback_type: feedbackType,
      conversation_id: currentSession.id,
      message_id: messageId,
    });
  };

  const visibleSessions = sessions.filter(
    (s) => s.isPersisted || s.messages.length > 0
  );

  return (
    <div className="app-shell">
      <Sidebar
        sessions={visibleSessions}
        activeSessionId={currentSession?.id || ""}
        onSelectSession={(id) => void handleSelectSession(id)}
        onDeleteSession={(id) => void handleDeleteSession(id)}
        onNewChat={handleNewChat}
        onOpenSettings={() => setSettingsOpen(true)}
        onOpenProfile={() => setProfileOpen(true)}
        ollamaStatus={ollamaStatus}
        searchStatus={searchStatus}
        backendReachable={backendReachable}
        isCheckingStatus={isCheckingStatus}
        isLoadingConversations={isLoadingConversations}
        onRefreshStatus={() => void checkEnvironmentStatus(true)}
        isOpen={sidebarOpen}
        isCollapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        onCloseMobile={() => setSidebarOpen(false)}
      />

      <main className="main-pane">
        <HeaderBar
          title={currentSession?.title || "New Chat"}
          researchMode={appSettings?.research_mode || "auto"}
          ollamaStatus={ollamaStatus}
          searchStatus={searchStatus}
          backendReachable={backendReachable}
          isCheckingStatus={isCheckingStatus}
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebarCollapse={() => setSidebarCollapsed((c) => !c)}
          onRefreshStatus={() => void checkEnvironmentStatus(true)}
          onOpenSettings={() => setSettingsOpen(true)}
          onOpenProfile={() => setProfileOpen(true)}
          onOpenSidebar={() => setSidebarOpen(true)}
        />

        {statusError && (
          <div
            className={`connection-banner ${
              !backendReachable || !ollamaStatus?.connected ? "err" : "warn"
            }`}
            role="status"
          >
            <div className="banner-content">
              <AlertTriangle size={16} style={{ flexShrink: 0 }} />
              <span>{statusError}</span>
            </div>
            <button
              type="button"
              className="banner-btn"
              onClick={() => void checkEnvironmentStatus(true)}
              disabled={isCheckingStatus}
            >
              {isCheckingStatus ? "Checking..." : "Recheck"}
            </button>
          </div>
        )}

        <div className="chat-scroll-area">
          <div className="chat-container">
            {isLoadingMessages ? (
              <div className="empty-state">
                <Loader2 size={24} className="spin" style={{ color: "var(--accent)" }} />
                <p className="empty-desc">Loading conversation history...</p>
              </div>
            ) : !currentSession || currentSession.messages.length === 0 ? (
              <EmptyState
                modelName={configuredModel}
                isReady={isReady}
                onSelectPrompt={(prompt) => void sendPrompt(prompt)}
              />
            ) : (
              <ChatMessages
                messages={currentSession.messages}
                onRetryLast={handleRetryLast}
                onSubmitFeedback={handleMessageFeedback}
                isStreaming={isStreaming}
              />
            )}
          </div>
        </div>

        <ChatInput
          value={inputValue}
          onChange={setInputValue}
          onSend={() => void sendPrompt(inputValue)}
          onStop={handleStopStreaming}
          isStreaming={isStreaming}
          isReady={isReady}
          modelName={configuredModel}
          researchMode={appSettings?.research_mode || "auto"}
          onChangeResearchMode={(mode) => void handleSaveSettings({ research_mode: mode })}
        />
      </main>

      <SettingsModal
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={appSettings}
        ollamaStatus={ollamaStatus}
        searchStatus={searchStatus}
        healthStatus={healthStatus}
        backendReachable={backendReachable}
        onSave={handleSaveSettings}
        onReset={handleResetSettings}
      />

      <CognitiveProfileModal
        isOpen={profileOpen}
        onClose={() => setProfileOpen(false)}
      />
    </div>
  );
}

export default App;
