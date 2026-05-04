import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  BarChart,
  Bar,
} from "recharts";
import "./index.css";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

function fmtPct(x) {
  if (x === undefined || x === null || Number.isNaN(Number(x))) return "-";
  return `${(Number(x) * 100).toFixed(2)}%`;
}

function fmtNum(x, digits = 2) {
  if (x === undefined || x === null || Number.isNaN(Number(x))) return "-";
  return Number(x).toFixed(digits);
}

function fmtMoney(x) {
  if (x === undefined || x === null || Number.isNaN(Number(x))) return "-";
  return `$${Number(x).toLocaleString(undefined, { maximumFractionDigits: 2 })}`;
}

function strategyLabel(s) {
  const map = {
    buy_and_hold: "Buy & Hold",
    sma_crossover: "SMA Crossover",
    rsi_mean_reversion: "RSI Mean Reversion",
    combined_rule: "Combined Rule",
    ml_random_forest: "ML Random Forest",
    ml_logistic_regression: "ML Logistic Regression",
    ml_xgboost: "ML XGBoost",
  };
  return map[s] || s;
}

async function apiFetch(path, options = {}) {
  const res = await fetch(`${API}${path}`, options);
  const text = await res.text();

  let data;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }

  if (!res.ok) {
    throw new Error(data.detail || data.message || data.raw || `HTTP ${res.status}`);
  }

  return data;
}

function Card({ title, children }) {
  return (
    <div className="rounded-2xl bg-white/10 p-5 shadow-xl border border-white/10">
      <h3 className="text-sm uppercase tracking-wide text-slate-300 mb-2">{title}</h3>
      <div>{children}</div>
    </div>
  );
}

function DataTable({ children }) {
  return (
    <div className="overflow-auto rounded-xl border border-white/10">
      <table className="min-w-full text-sm">{children}</table>
    </div>
  );
}

function App() {
  const [metrics, setMetrics] = useState({});
  const [backtest, setBacktest] = useState(null);
  const [signal, setSignal] = useState(null);
  const [trades, setTrades] = useState([]);
  const [strategy, setStrategy] = useState("sma_crossover");
  const [timeframe, setTimeframe] = useState("1d");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState("Ready.");
  const [error, setError] = useState("");
  const [comparison, setComparison] = useState([]);
  const [bestStrategy, setBestStrategy] = useState("-");
  const [history, setHistory] = useState([]);
  const [dataStatus, setDataStatus] = useState(null);

  async function runAction(label, fn) {
    setLoading(true);
    setError("");
    setStatus(label);

    try {
      await fn();
      setStatus(`${label} complete.`);
    } catch (err) {
      console.error(err);
      setError(err.message || "Unknown error");
      setStatus(`${label} failed.`);
    } finally {
      setLoading(false);
    }
  }

  async function refreshHistory() {
    const rows = await apiFetch("/backtests/history?limit=15");
    setHistory(rows);
  }

  async function ingest() {
    await runAction("Ingesting BTC data", async () => {
      const result = await apiFetch(
        `/market-data/ingest?timeframe=${timeframe}&start=2014-09-17`,
        { method: "POST" }
      );
      setDataStatus(result);
      setStatus(`Ingest complete: ${result.rows} rows from ${result.first_timestamp} to ${result.last_timestamp}`);
    });
  }

  async function runBacktest() {
    await runAction("Running backtest", async () => {
      const data = await apiFetch(`/backtests/run?strategy=${strategy}&timeframe=${timeframe}&persist=true`, {
        method: "POST",
      });
      setBacktest(data);
      setMetrics(data.metrics || {});
      setTrades(data.trades || []);
      await refreshHistory();
    });
  }

  async function compareStrategies() {
    await runAction("Comparing strategies", async () => {
      const data = await apiFetch(`/backtests/compare?timeframe=${timeframe}`);
      setComparison(data.results || []);
      setBestStrategy(data.best_strategy || "-");
    });
  }

  async function trainAndSignal() {
    await runAction("Training ML model and generating signal", async () => {
      await apiFetch(`/models/train?timeframe=${timeframe}`, { method: "POST" });
      const data = await apiFetch(`/signals/generate?timeframe=${timeframe}&model_name=random_forest&persist=true`, {
        method: "POST",
      });
      setSignal(data);
    });
  }

  async function loadBacktest(id) {
    await runAction(`Loading backtest #${id}`, async () => {
      const data = await apiFetch(`/backtests/${id}`);
      setBacktest(data);
      setMetrics(data.metrics || {});
      setTrades(data.trades || []);
      setStrategy(data.strategy || strategy);
      setTimeframe(data.timeframe || timeframe);
    });
  }

  useEffect(() => {
    apiFetch("/health")
      .then(() => refreshHistory())
      .catch((err) => setError(`Backend health check failed: ${err.message}`));
  }, []);

  const curve = backtest?.equity_curve || [];
  const chartData = comparison.filter((x) => !x.error).map((x) => ({
    strategy: strategyLabel(x.strategy),
    total_return: Number((x.total_return || 0) * 100),
    sharpe_ratio: Number(x.sharpe_ratio || 0),
  }));

  return (
    <main className="min-h-screen p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        <header className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
          <div>
            <h1 className="text-4xl font-bold">QuantFlow AI</h1>
            <p className="text-slate-300 mt-2">
              BTC trading research, backtesting, ML signal, and risk analytics platform.
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            <select
              className="bg-slate-900 border border-white/20 rounded-xl px-3 py-2"
              value={timeframe}
              onChange={(e) => setTimeframe(e.target.value)}
            >
              <option value="1d">1d</option>
              <option value="4h">4h</option>
              <option value="1h">1h</option>
              <option value="15m">15m</option>
            </select>

            <select
              className="bg-slate-900 border border-white/20 rounded-xl px-3 py-2"
              value={strategy}
              onChange={(e) => setStrategy(e.target.value)}
            >
              <option value="buy_and_hold">Buy & Hold</option>
              <option value="sma_crossover">SMA Crossover</option>
              <option value="rsi_mean_reversion">RSI Mean Reversion</option>
              <option value="combined_rule">Combined Rule</option>
              <option value="ml_random_forest">ML Random Forest</option>
              <option value="ml_logistic_regression">ML Logistic Regression</option>
              <option value="ml_xgboost">ML XGBoost</option>
            </select>

            <button disabled={loading} className="rounded-xl bg-blue-500 px-4 py-2 font-semibold disabled:opacity-50" onClick={ingest}>
              Ingest Data
            </button>
            <button disabled={loading} className="rounded-xl bg-emerald-500 px-4 py-2 font-semibold disabled:opacity-50" onClick={runBacktest}>
              Run Backtest
            </button>
            <button disabled={loading} className="rounded-xl bg-orange-500 px-4 py-2 font-semibold disabled:opacity-50" onClick={compareStrategies}>
              Compare
            </button>
            <button disabled={loading} className="rounded-xl bg-purple-500 px-4 py-2 font-semibold disabled:opacity-50" onClick={trainAndSignal}>
              Train ML + Signal
            </button>
          </div>
        </header>

        <div className="rounded-xl bg-white/10 border border-white/10 p-3">
          <div className="font-semibold">{status}</div>
          {loading && <div className="text-sm text-slate-300 mt-1">Working...</div>}
          {error && <pre className="mt-2 whitespace-pre-wrap text-sm text-red-300 bg-red-950/40 p-3 rounded-xl">{error}</pre>}
        </div>

        <section className="grid grid-cols-1 md:grid-cols-5 gap-4">
          <Card title="Strategy">
            <div className="text-xl font-bold">{strategyLabel(strategy)}</div>
          </Card>
          <Card title="Best Strategy">
            <div className="text-xl font-bold">{strategyLabel(bestStrategy)}</div>
          </Card>
          <Card title="Total Return">
            <div className="text-3xl font-bold">{fmtPct(metrics.total_return)}</div>
          </Card>
          <Card title="Max Drawdown">
            <div className="text-3xl font-bold">{fmtPct(metrics.max_drawdown)}</div>
          </Card>
          <Card title="Sharpe">
            <div className="text-3xl font-bold">{metrics.sharpe_ratio === undefined ? "-" : fmtNum(metrics.sharpe_ratio)}</div>
          </Card>
        </section>

        <section className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-2 rounded-2xl bg-white/10 p-5 border border-white/10 min-w-0">
            <h2 className="text-xl font-bold mb-4">Equity Curve</h2>
            <div className="w-full overflow-x-auto" style={{ height: "384px", minHeight: "384px" }}>
              {curve.length > 0 ? (
                <LineChart width={900} height={384} data={curve}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp" hide />
                  <YAxis />
                  <Tooltip />
                  <Line type="monotone" dataKey="equity" dot={false} strokeWidth={2} />
                </LineChart>
              ) : (
                <div className="h-full flex items-center justify-center text-slate-300">
                  Run a backtest to display the equity curve.
                </div>
              )}
            </div>
          </div>

          <div className="space-y-4">
            <Card title="Latest ML Signal">
              {signal ? (
                <div className="space-y-2">
                  <div className="text-2xl font-bold">
                    {signal.signal === 1 ? "BUY / RISK-ON" : "NO TRADE"}
                  </div>
                  <div>Confidence: {fmtPct(signal.confidence)}</div>
                  <div>Close: {fmtMoney(signal.close)}</div>
                  <pre className="text-xs bg-black/30 p-3 rounded-xl overflow-auto">
                    {JSON.stringify(signal.reason_features, null, 2)}
                  </pre>
                </div>
              ) : (
                <p className="text-slate-300">Generate a signal to populate this panel.</p>
              )}
            </Card>

            <Card title="Data / Risk">
              <div className="space-y-1 text-sm">
                <div>Timeframe: {timeframe}</div>
                <div>Rows Loaded: {dataStatus?.rows ?? "-"}</div>
                <div>Data Source: {dataStatus?.source ?? "coinbase"}</div>
                <div>Trades: {metrics.number_of_trades ?? "-"}</div>
                <div>Win Rate: {fmtPct(metrics.win_rate)}</div>
                <div>Profit Factor: {fmtNum(metrics.profit_factor)}</div>
                <div>Fees Paid: {fmtMoney(metrics.fees_paid)}</div>
                <div>Benchmark: {fmtPct(metrics.benchmark_return)}</div>
              </div>
            </Card>
          </div>
        </section>

        <section className="rounded-2xl bg-white/10 p-5 border border-white/10">
          <h2 className="text-xl font-bold mb-4">Strategy Comparison</h2>

          {chartData.length > 0 && (
            <div className="w-full overflow-x-auto mb-5" style={{ height: "320px", minHeight: "320px" }}>
              <BarChart width={900} height={320} data={chartData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="strategy" />
                <YAxis />
                <Tooltip />
                <Bar dataKey="total_return" />
              </BarChart>
            </div>
          )}

          <DataTable>
            <thead className="bg-black/20 text-slate-300">
              <tr>
                <th className="text-left p-2">Strategy</th>
                <th className="text-right p-2">Return</th>
                <th className="text-right p-2">Sharpe</th>
                <th className="text-right p-2">Max DD</th>
                <th className="text-right p-2">Win Rate</th>
                <th className="text-right p-2">Profit Factor</th>
                <th className="text-right p-2">Trades</th>
                <th className="text-left p-2">Error</th>
              </tr>
            </thead>
            <tbody>
              {comparison.map((r, i) => (
                <tr key={i} className="border-t border-white/10">
                  <td className="p-2 font-semibold">{strategyLabel(r.strategy)}</td>
                  <td className="p-2 text-right">{r.error ? "-" : fmtPct(r.total_return)}</td>
                  <td className="p-2 text-right">{r.error ? "-" : fmtNum(r.sharpe_ratio)}</td>
                  <td className="p-2 text-right">{r.error ? "-" : fmtPct(r.max_drawdown)}</td>
                  <td className="p-2 text-right">{r.error ? "-" : fmtPct(r.win_rate)}</td>
                  <td className="p-2 text-right">{r.error ? "-" : fmtNum(r.profit_factor)}</td>
                  <td className="p-2 text-right">{r.error ? "-" : r.number_of_trades}</td>
                  <td className="p-2 text-red-300">{r.error || ""}</td>
                </tr>
              ))}
            </tbody>
          </DataTable>
        </section>

        <section className="rounded-2xl bg-white/10 p-5 border border-white/10">
          <h2 className="text-xl font-bold mb-4">Backtest History</h2>
          <DataTable>
            <thead className="bg-black/20 text-slate-300">
              <tr>
                <th className="text-left p-2">ID</th>
                <th className="text-left p-2">Strategy</th>
                <th className="text-left p-2">TF</th>
                <th className="text-right p-2">Return</th>
                <th className="text-right p-2">Sharpe</th>
                <th className="text-right p-2">Max DD</th>
                <th className="text-right p-2">Trades</th>
                <th className="text-left p-2">Created</th>
                <th className="text-left p-2">Load</th>
              </tr>
            </thead>
            <tbody>
              {history.map((r) => (
                <tr key={r.id} className="border-t border-white/10">
                  <td className="p-2">{r.id}</td>
                  <td className="p-2 font-semibold">{strategyLabel(r.strategy)}</td>
                  <td className="p-2">{r.timeframe}</td>
                  <td className="p-2 text-right">{fmtPct(r.total_return)}</td>
                  <td className="p-2 text-right">{fmtNum(r.sharpe_ratio)}</td>
                  <td className="p-2 text-right">{fmtPct(r.max_drawdown)}</td>
                  <td className="p-2 text-right">{r.number_of_trades}</td>
                  <td className="p-2">{r.created_at}</td>
                  <td className="p-2">
                    <button className="rounded-lg bg-white/10 px-3 py-1" onClick={() => loadBacktest(r.id)}>
                      Load
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </DataTable>
        </section>

        <section className="rounded-2xl bg-white/10 p-5 border border-white/10">
          <h2 className="text-xl font-bold mb-4">Trade History</h2>
          <DataTable>
            <thead className="bg-black/20 text-slate-300">
              <tr>
                <th className="text-left p-2">Entry</th>
                <th className="text-left p-2">Exit</th>
                <th className="text-right p-2">Entry Price</th>
                <th className="text-right p-2">Exit Price</th>
                <th className="text-right p-2">P/L</th>
                <th className="text-left p-2">Reason</th>
              </tr>
            </thead>
            <tbody>
              {trades.slice(-25).reverse().map((t, i) => (
                <tr key={i} className="border-t border-white/10">
                  <td className="p-2">{t.entry_timestamp}</td>
                  <td className="p-2">{t.exit_timestamp || "open"}</td>
                  <td className="p-2 text-right">{fmtMoney(t.entry_price)}</td>
                  <td className="p-2 text-right">{fmtMoney(t.exit_price)}</td>
                  <td className="p-2 text-right">{fmtMoney(t.pnl)}</td>
                  <td className="p-2">{t.exit_reason || "open"}</td>
                </tr>
              ))}
            </tbody>
          </DataTable>
        </section>
      </div>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);