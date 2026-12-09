import { useCallback, useEffect, useState } from "react";
import { fetchExperiments, fetchStatus } from "./api";
import { Sidebar } from "./components/Sidebar";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { InspectPage } from "./pages/InspectPage";
import { OverviewPage } from "./pages/OverviewPage";
import type { ExperimentsData, NavSection, SystemStatus } from "./types";

function parseHashSection(): NavSection {
  const hash = window.location.hash.replace(/^#\/?/, "").toLowerCase();
  if (hash === "inspect") return "inspect";
  if (hash === "experiments") return "experiments";
  return "overview";
}

export function App() {
  const [section, setSection] = useState<NavSection>(() => parseHashSection());
  const [collapsed, setCollapsed] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [experiments, setExperiments] = useState<ExperimentsData | null>(null);
  const [selectedCheckpointId, setSelectedCheckpointId] = useState("dtd_vn_finetuned");
  const [statusError, setStatusError] = useState<string | null>(null);
  const [experimentsError, setExperimentsError] = useState<string | null>(null);

  const loadError = statusError ?? experimentsError;

  const navigate = useCallback((next: NavSection) => {
    setSection(next);
    const nextHash = `#${next}`;
    if (window.location.hash !== nextHash) {
      window.history.pushState(null, "", nextHash);
    }
    const reduceMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  }, []);

  useEffect(() => {
    const onHashChange = () => setSection(parseHashSection());
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      if (e.key === "1") {
        e.preventDefault();
        navigate("overview");
      } else if (e.key === "2") {
        e.preventDefault();
        navigate("inspect");
      } else if (e.key === "3") {
        e.preventDefault();
        navigate("experiments");
      }
    };
    window.addEventListener("hashchange", onHashChange);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("hashchange", onHashChange);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [navigate]);

  const refreshStatus = useCallback(async () => {
    try {
      const nextStatus = await fetchStatus();
      setStatus(nextStatus);
      setStatusError(null);
    } catch {
      setStatusError(
        "Không thể kết nối tới FastAPI backend (http://127.0.0.1:8000). Hãy khởi chạy máy chủ API trước khi sử dụng.",
      );
    }
  }, []);

  const refreshExperiments = useCallback(async () => {
    try {
      const data = await fetchExperiments();
      setExperiments(data);
      setExperimentsError(null);
    } catch {
      setExperimentsError("Không thể tải dữ liệu thực nghiệm từ FastAPI backend.");
    }
  }, []);

  const retryAll = useCallback(() => {
    setStatusError(null);
    setExperimentsError(null);
    void refreshStatus();
    void refreshExperiments();
  }, [refreshStatus, refreshExperiments]);

  useEffect(() => {
    void refreshStatus();
    void refreshExperiments();
  }, [refreshStatus, refreshExperiments]);

  return (
    <div className="app-shell">
      <Sidebar
        active={section}
        onSelect={navigate}
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((v) => !v)}
        readyCount={status?.ready_checkpoints ?? 0}
        totalCount={status?.total_checkpoints ?? 6}
        statusLoaded={status !== null}
        statusError={statusError}
      />

      <main className="main-content">
        <div className="block-container">
          {loadError && (
            <div
              className="callout callout-danger"
              role="alert"
              style={{
                marginBottom: "1.25rem",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.75rem",
                flexWrap: "wrap",
              }}
            >
              <span>
                <strong>Lỗi kết nối API:</strong> {loadError}
              </span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={retryAll}
              >
                Thử lại
              </button>
            </div>
          )}

          {section === "overview" && (
            <OverviewPage
              status={status}
              statusError={statusError}
              experiments={experiments}
              onNavigate={navigate}
              onSelectCheckpoint={setSelectedCheckpointId}
              onRetryStatus={retryAll}
            />
          )}

          <div hidden={section !== "inspect"}>
            <InspectPage
              status={status}
              statusError={statusError}
              selectedCheckpointId={selectedCheckpointId}
              onSelectCheckpointId={setSelectedCheckpointId}
              onRefreshStatus={() => void refreshStatus()}
              onRetryStatus={retryAll}
            />
          </div>

          {section === "experiments" && (
            <ExperimentsPage
              experiments={experiments}
              status={status}
              loadError={experimentsError}
              onRetry={retryAll}
            />
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
