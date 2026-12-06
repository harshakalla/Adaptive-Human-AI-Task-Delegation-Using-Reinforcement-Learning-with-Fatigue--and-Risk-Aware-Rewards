import React, { useEffect, useRef, useState } from 'react'
import { Cell, LineChart, Line, XAxis, YAxis, Tooltip, Legend, CartesianGrid, ResponsiveContainer, BarChart, Bar, ErrorBar, Area, ComposedChart } from 'recharts'

const COL = ['#d95f02', '#1b9e77', '#7570b3']
const ACT = ['Human', 'AI', 'AI + Review']
const SCN = { low_cal: 'Low workload', medium_cal: 'Medium workload', high_cal: 'High workload', medium_over: 'Medium, over-confident AI' }
const METH_COL = { DQN: '#8b1e3f', PPO: '#c9748a', LinUCB: '#e0a24c', 'Always-AI': '#1b9e77', 'Always-Human': '#d95f02', 'Confidence-Threshold': '#4a6fa5', Random: '#999' }

const Bar1 = ({ label, v, color }) => (<div><div className="row"><span>{label}</span><b>{v.toFixed(2)}</b></div><div className="bar"><div style={{ width: `${Math.min(1, Math.max(0, v)) * 100}%`, background: color }} /></div></div>)

/* ----------------------------------------------------------- LIVE */
const HP = new URLSearchParams(window.location.hash.slice(1))
function Live({ meta, ds }) {
  const [cfg, setCfg] = useState({ scenario: HP.get('scenario') || 'high', agent: HP.get('agent') || 'DQN', compare: HP.get('compare') || 'Always-AI', seed: HP.get('seed') || 42, speed: HP.get('speed') || 0.3, calibrated: '1' })
  const [ev, setEv] = useState([]); const [running, setRunning] = useState(false); const es = useRef(null)
  const set = (k, v) => setCfg(c => ({ ...c, [k]: v }))
  const stop = () => { es.current?.close(); setRunning(false) }
  const start = () => {
    stop(); setEv([])
    const q = new URLSearchParams({ ...cfg, data: ds }).toString()
    const s = new EventSource(`/api/stream?${q}`); es.current = s; setRunning(true)
    s.onmessage = m => setEv(e => [...e, JSON.parse(m.data)])
    s.addEventListener('done', stop); s.onerror = () => stop()
  }
  useEffect(() => { if (HP.get('autostart')) start(); return () => es.current?.close() }, [])
  const last = ev[ev.length - 1]
  const chart = ev.map(e => ({ step: e.step, [cfg.agent]: +e.agent.cum_reward.toFixed(2), [cfg.compare]: +e.baseline.cum_reward.toFixed(2), 'Fatigue (agent)': +e.agent.fatigue.toFixed(3), 'Fatigue (compare)': +e.baseline.fatigue.toFixed(3) }))
  const humanShare = ev.length ? ev.filter(e => e.agent.action_id !== 1).length / ev.length : 0
  const sc = last?.agent.scores
  return (<>
    <div className="explain">Each task arrives with a complexity, urgency, risk and an AI confidence score. The agent picks <b>Human</b>, <b>AI</b> or <b>AI + Review</b> while watching how tired the human is. The same task stream is replayed for a baseline so you can compare live.</div>
    <div className="card"><div className="controls">
      <label>Workload<select value={cfg.scenario} onChange={e => set('scenario', e.target.value)}>{meta.scenarios.map(s => <option key={s}>{s}</option>)}</select></label>
      {ds === 'synthetic' && <label>AI calibration<select value={cfg.calibrated} onChange={e => set('calibrated', e.target.value)}><option value="1">Calibrated</option><option value="0">Over-confident</option></select></label>}
      <label>Agent<select value={cfg.agent} onChange={e => set('agent', e.target.value)}>{meta.agents.map(s => <option key={s}>{s}</option>)}</select></label>
      <label>Compare with<select value={cfg.compare} onChange={e => set('compare', e.target.value)}>{meta.agents.filter(a => a !== cfg.agent).map(s => <option key={s}>{s}</option>)}</select></label>
      <label>Seed<input type="number" value={cfg.seed} onChange={e => set('seed', e.target.value)} style={{ width: 80 }} /></label>
      <label>Speed<select value={cfg.speed} onChange={e => set('speed', e.target.value)}><option value="0.8">Slow</option><option value="0.3">Normal</option><option value="0.08">Fast</option><option value="0.01">Instant</option></select></label>
      {running ? <button className="btn sec" onClick={stop}>Stop</button> : <button className="btn" onClick={start}>▶ Start shift (200 tasks)</button>}
    </div></div>
    {!last ? <div className="card sub">Press Start to watch the agent delegate a 200-task shift in real time.</div> : <>
      <div className="grid g4">
        <div className="card"><div className="sub">Task #{last.step} / 200</div><div className="stat">{(last.agent.cum_reward).toFixed(1)}</div><div className="sub">{cfg.agent} cumulative reward</div></div>
        <div className="card"><div className="sub">Reward gap</div><div className="stat" style={{ color: last.agent.cum_reward >= last.baseline.cum_reward ? '#1b9e77' : '#c0392b' }}>{(last.agent.cum_reward - last.baseline.cum_reward >= 0 ? '+' : '') + (last.agent.cum_reward - last.baseline.cum_reward).toFixed(1)}</div><div className="sub">vs {cfg.compare} ({last.baseline.cum_reward.toFixed(1)})</div></div>
        <div className="card"><div className="sub">Accuracy so far</div><div className="stat">{(last.agent.accuracy * 100).toFixed(0)}%</div><div className="sub">{cfg.compare}: {(last.baseline.accuracy * 100).toFixed(0)}%</div></div>
        <div className="card"><div className="sub">Human share of tasks</div><div className="stat">{(humanShare * 100).toFixed(0)}%</div><div className="sub">Human fatigue now: {last.agent.fatigue.toFixed(2)}</div></div>
      </div>
      <div className="grid g2">
        <div className="card"><h3>Incoming task</h3>
          <Bar1 label="Complexity" v={last.task.complexity} color="#8b1e3f" /><Bar1 label="Urgency" v={last.task.urgency} color="#e0a24c" />
          <Bar1 label={`Risk (${last.risk_label})`} v={last.task.risk} color="#c0392b" /><Bar1 label="AI confidence" v={last.task.ai_conf} color="#1b9e77" />
          <Bar1 label="Human fatigue" v={last.agent.fatigue} color="#d95f02" /><Bar1 label="Queue backlog" v={last.task.queue} color="#4a6fa5" /></div>
        <div className="card"><h3>Decision</h3>
          <span className={`badge b${last.agent.action_id}`}>{last.agent.action}</span>
          <span style={{ marginLeft: 14 }} className={last.agent.correct ? 'ok' : 'bad'}>{last.agent.correct ? '✔ correct' : '✘ error'} · reward {last.agent.reward.toFixed(2)}</span>
          <p className="sub">{cfg.compare} would choose: <b>{last.baseline.action}</b> ({last.baseline.correct ? 'correct' : 'error'})</p>
          {sc && <><h3 style={{ marginTop: 14 }}>Why? {cfg.agent === 'PPO' ? 'Policy probabilities' : 'Action values'}</h3>
            {sc.map((v, i) => { const mn = Math.min(...sc), mx = Math.max(...sc), p = mx === mn ? 0.5 : (v - mn) / (mx - mn); return (<div key={i}><div className="row"><span>{ACT[i]}</span><b>{v.toFixed(2)}</b></div><div className="bar"><div style={{ width: `${5 + p * 95}%`, background: COL[i] }} /></div></div>) })}</>}
        </div></div>
      <div className="grid g2">
        <div className="card"><h3>Cumulative reward</h3><ResponsiveContainer width="100%" height={260}><LineChart data={chart}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="step" /><YAxis /><Tooltip /><Legend />
          <Line dataKey={cfg.agent} stroke="#8b1e3f" dot={false} strokeWidth={2} isAnimationActive={false} /><Line dataKey={cfg.compare} stroke="#888" dot={false} strokeWidth={2} isAnimationActive={false} /></LineChart></ResponsiveContainer></div>
        <div className="card"><h3>Human fatigue</h3><ResponsiveContainer width="100%" height={260}><LineChart data={chart}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="step" /><YAxis domain={[0, 1]} /><Tooltip /><Legend />
          <Line dataKey="Fatigue (agent)" stroke="#8b1e3f" dot={false} strokeWidth={2} isAnimationActive={false} /><Line dataKey="Fatigue (compare)" stroke="#888" dot={false} strokeWidth={2} isAnimationActive={false} /></LineChart></ResponsiveContainer></div></div>
      <div className="card"><h3>Decision feed</h3><table><thead><tr><th>#</th><th>Risk</th><th>AI conf</th><th>Fatigue</th><th>Decision</th><th>Outcome</th><th>Reward</th></tr></thead><tbody>
        {ev.slice(-10).reverse().map(e => <tr key={e.step}><td>{e.step}</td><td>{e.task.risk.toFixed(2)}</td><td>{e.task.ai_conf.toFixed(2)}</td><td>{e.agent.fatigue.toFixed(2)}</td><td><span className="pill" style={{ background: COL[e.agent.action_id] }}>{e.agent.action}</span></td><td className={e.agent.correct ? 'ok' : 'bad'}>{e.agent.correct ? 'correct' : 'error'}</td><td>{e.agent.reward.toFixed(2)}</td></tr>)}</tbody></table></div></>}
  </>)
}

/* ----------------------------------------------------------- RESULTS */
function Results({ data, ds }) {
  const [sc, setSc] = useState('medium_cal')
  if (!data) return <div className="card">Loading…</div>
  const rows = data.summary.filter(r => r.scenario === sc)
  const o5 = data.o5
  const mk = (key, title) => (<div className="card"><h3>{title}</h3><ResponsiveContainer width="100%" height={280}><BarChart data={rows.map(r => ({ method: r.method, v: +r[key + '_mean'].toFixed(3), sd: r[key + '_std'] }))}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="method" interval={0} angle={-20} textAnchor="end" height={60} fontSize={11} /><YAxis /><Tooltip />
    <Bar dataKey="v" fill="#8b1e3f" isAnimationActive={false}>{rows.map(r => <Cell key={r.method} fill={METH_COL[r.method]} />)}<ErrorBar dataKey="sd" width={4} /></Bar></BarChart></ResponsiveContainer></div>)
  return (<>
    <div className="explain">Every method was tested on the same 1,000 random shifts. The RL agents were trained with 5 different random seeds; error bars show the spread.</div>
    <div className="controls card"><label>Scenario<select value={sc} onChange={e => setSc(e.target.value)}>{Object.entries(SCN).filter(([k]) => ds === 'synthetic' || k !== 'medium_over').map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label></div>
    <div className="grid g2">{mk('reward', 'Mean cumulative reward per shift (higher is better)')}{mk('risk_weighted_error', 'Risk-weighted error (lower is better)')}</div>
    <div className="card"><h3>All metrics</h3><table><thead><tr><th>Method</th><th>Reward</th><th>Accuracy</th><th>Risk-wtd error</th><th>Time</th><th>Deferral</th><th>Mean fatigue</th><th>Peak fatigue</th></tr></thead><tbody>
      {rows.map(r => <tr key={r.method}><td><b>{r.method}</b></td><td>{r.reward_mean.toFixed(1)} ± {r.reward_std.toFixed(1)}</td><td>{(r.accuracy_mean * 100).toFixed(1)}%</td><td>{r.risk_weighted_error_mean.toFixed(3)}</td><td>{r.completion_time_mean.toFixed(2)}</td><td>{(r.deferral_rate_mean * 100).toFixed(0)}%</td><td>{r.mean_fatigue_mean.toFixed(2)}</td><td>{r.peak_fatigue_mean.toFixed(2)}</td></tr>)}</tbody></table></div>
    <div className="card"><h3>Objective O5: DQN vs best baseline (target ≥ 10% higher reward and lower risk-weighted error){ds === 'cifar10h' ? ' – target not met on CIFAR-10H' : ''}</h3><table><thead><tr><th>Scenario</th><th>Best baseline</th><th>Baseline reward</th><th>DQN reward</th><th>Gain</th><th>Risk-wtd error</th><th>Target met</th></tr></thead><tbody>
      {o5.map(r => <tr key={r.scenario}><td>{SCN[r.scenario]}</td><td>{r.best_baseline}</td><td>{r.baseline_reward.toFixed(1)}</td><td>{r.dqn_reward.toFixed(1)}</td><td><b>+{r.reward_gain_pct.toFixed(1)}%</b></td><td>{r.baseline_rwe.toFixed(3)} → {r.dqn_rwe.toFixed(3)}</td><td className={r.meets_10pct_target ? 'ok' : 'bad'}>{r.meets_10pct_target ? '✔' : '✘'}</td></tr>)}</tbody></table></div>
  </>)
}

function Curves({ data }) {
  const [sc, setSc] = useState('medium'); if (!data) return null
  const d = data.curves.filter(r => r.scenario === sc); const ts = [...new Set(d.map(r => r.timestep))]
  const rows = ts.map(t => { const o = { t: Math.round(t) }; d.filter(r => r.timestep === t).forEach(r => { o[r.algo] = +r.mean.toFixed(1) }); return o })
  return (<><div className="explain">Learning curves: reward per training shift as the agent practises. Rising and flattening means it learned a stable policy.</div>
    <div className="controls card"><label>Scenario<select value={sc} onChange={e => setSc(e.target.value)}>{['low', 'medium', 'high'].map(s => <option key={s}>{s}</option>)}</select></label></div>
    <div className="card"><ResponsiveContainer width="100%" height={360}><LineChart data={rows}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="t" /><YAxis /><Tooltip /><Legend /><Line isAnimationActive={false} dataKey="DQN" stroke="#8b1e3f" dot={false} strokeWidth={2} /><Line isAnimationActive={false} dataKey="PPO" stroke="#4a6fa5" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div></>)
}

function Heat({ grid, xl, yl, title }) {
  const A = grid[0].map((_, j) => 0).length // 21
  const cells = []
  for (let r = A - 1; r >= 0; r--) for (let c = 0; c < A; c++) {
    const v = [0, 1, 2].map(k => grid[k][r][c]); const k = v.indexOf(Math.max(...v))
    cells.push(<div key={r + '-' + c} style={{ background: COL[k], opacity: 0.45 + 0.55 * v[k] }} title={`${ACT[k]} (${Math.round(v[k] * 100)}% of seeds)`} />)
  }
  return (<div className="card"><h3>{title}</h3><div className="hm">{cells}</div><div className="row sub" style={{ marginTop: 4 }}><span>{xl} 0 → 1</span><span>↑ {yl}</span></div></div>)
}
function Policy({ ds }) {
  const [g, setG] = useState(null); const [sc, setSc] = useState('high')
  useEffect(() => { setG(null); fetch(`/api/policy_grids?data=${ds}`).then(r => r.json()).then(setG) }, [ds])
  if (!g) return null; const G = g.grids[sc]
  return (<><div className="explain">What did the agent learn? Each square is a type of task; the colour is the action most DQN seeds choose. Compare the fresh human with the tired human.</div>
    <div className="controls card"><label>Trained on workload<select value={sc} onChange={e => setSc(e.target.value)}>{['low', 'medium', 'high'].map(s => <option key={s}>{s}</option>)}</select></label>
      <div className="legend">{ACT.map((a, i) => <span key={a}><i className="dot" style={{ background: COL[i] }} />{a}</span>)}</div></div>
    <div className="grid g2"><Heat grid={G.risk_conf_lowfat} xl="AI confidence" yl="Task risk" title="Fresh human (fatigue 0.1)" /><Heat grid={G.risk_conf_highfat} xl="AI confidence" yl="Task risk" title="Tired human (fatigue 0.8)" />
      <Heat grid={G.fat_cx} xl="Task complexity" yl="Human fatigue" title="High AI confidence (0.8)" /><Heat grid={G.fat_cx_lowconf} xl="Task complexity" yl="Human fatigue" title="Low AI confidence (0.5)" /></div></>)
}

function Sweeps({ data, ds }) {
  const [p, setP] = useState('arrival_rate'); const [m, setM] = useState('reward'); if (!data) return null
  if (ds === 'cifar10h') return <div className="card">The sensitivity sweeps were run only in the synthetic simulator. Switch the data source to Synthetic simulator to view them.</div>
  const names = { arrival_rate: 'Workload (arrival rate)', risk_scale: 'Task risk scale', overconfidence: 'AI over-confidence', human_base_acc: 'Human base accuracy' }
  const d = data.sweeps.filter(r => r.param === p); const vals = [...new Set(d.map(r => r.value))]
  const rows = vals.map(v => { const o = { v }; d.filter(r => r.value === v).forEach(r => { o[r.method] = +r[m].toFixed(3) }); return o })
  return (<><div className="explain">Sensitivity: agents trained on medium workload are tested when conditions change. A robust policy stays on top.</div>
    <div className="controls card"><label>Parameter<select value={p} onChange={e => setP(e.target.value)}>{Object.entries(names).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
      <label>Metric<select value={m} onChange={e => setM(e.target.value)}>{['reward', 'risk_weighted_error', 'accuracy', 'completion_time', 'deferral_rate', 'mean_fatigue'].map(s => <option key={s}>{s}</option>)}</select></label></div>
    <div className="card"><ResponsiveContainer width="100%" height={380}><LineChart data={rows}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="v" /><YAxis /><Tooltip /><Legend />{Object.keys(METH_COL).map(k => <Line isAnimationActive={false} key={k} dataKey={k} stroke={METH_COL[k]} strokeWidth={k === 'DQN' ? 3 : 1.5} />)}</LineChart></ResponsiveContainer></div></>)
}

function WhatIf({ ds }) {
  const [x, setX] = useState({ complexity: .4, urgency: .4, risk: .5, ai_conf: .8, fatigue: .3, queue: .2 }); const [sc, setSc] = useState('medium'); const [out, setOut] = useState([])
  useEffect(() => { fetch('/api/whatif', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...x, scenario: sc, data: ds }) }).then(r => r.json()).then(setOut) }, [x, sc, ds])
  const labels = { complexity: 'Complexity', urgency: 'Urgency', risk: 'Risk', ai_conf: 'AI confidence', fatigue: 'Human fatigue', queue: 'Queue backlog' }
  return (<><div className="explain">Design your own task and see what every agent would do. Try high risk + low AI confidence, then raise the fatigue.</div>
    <div className="grid g2"><div className="card"><h3>Task</h3>
      {Object.keys(labels).map(k => <div key={k}><div className="row"><span>{labels[k]}</span><b>{x[k].toFixed(2)}</b></div><input type="range" min="0" max="1" step="0.01" value={x[k]} style={{ width: '100%' }} onChange={e => setX({ ...x, [k]: +e.target.value })} /></div>)}
      <label className="sub">Agents trained on <select value={sc} onChange={e => setSc(e.target.value)}>{['low', 'medium', 'high'].map(s => <option key={s}>{s}</option>)}</select></label></div>
      <div className="card"><h3>Decisions</h3><table><thead><tr><th>Agent</th><th>Decision</th></tr></thead><tbody>{out.map(o => <tr key={o.agent}><td>{o.agent}</td><td><span className="pill" style={{ background: COL[ACT.indexOf(o.action)] || '#999' }}>{o.action}</span></td></tr>)}</tbody></table></div></div></>)
}


function Play({ meta, ds }) {
  const [cfg, setCfg] = useState({ scenario: 'high', agent: 'DQN', seed: 7 })
  const [g, setG] = useState(null); const [last, setLast] = useState(null); const [hist, setHist] = useState([])
  const start = async () => {
    const r = await fetch('/api/play/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...cfg, seed: +cfg.seed, data: ds }) }).then(r => r.json())
    setG(r); setLast(null); setHist([])
  }
  const act = async a => {
    const r = await fetch('/api/play/step', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session: g.session, action: a }) }).then(r => r.json())
    setLast(r); setHist(h => [...h, { step: r.step, You: +r.you.cum.toFixed(2), Agent: +r.agent.cum.toFixed(2), 'Your fatigue': +r.you.fatigue.toFixed(3), 'Agent fatigue': +r.agent.fatigue.toFixed(3) }])
    setG(x => ({ ...x, task: r.task, step: r.step, done: r.done }))
  }
  const t = g?.task
  return (<>
    <div className="explain">Play the delegator yourself. For every task choose Human, AI or AI + Review. The agent receives exactly the same tasks, and both scores update after every choice. Watch the fatigue chart: a human who takes too many tasks gets tired.</div>
    <div className="card"><div className="controls">
      <label>Workload<select value={cfg.scenario} onChange={e => setCfg({ ...cfg, scenario: e.target.value })}>{meta.scenarios.map(s => <option key={s}>{s}</option>)}</select></label>
      <label>Agent to beat<select value={cfg.agent} onChange={e => setCfg({ ...cfg, agent: e.target.value })}>{['DQN', 'PPO', 'LinUCB', 'Confidence-Threshold'].map(s => <option key={s}>{s}</option>)}</select></label>
      <label>Seed<input type="number" value={cfg.seed} onChange={e => setCfg({ ...cfg, seed: e.target.value })} style={{ width: 80 }} /></label>
      <button className="btn" onClick={start}>{g ? 'Restart' : '▶ Start'}</button></div></div>
    {g && <>
      <div className="grid g4">
        <div className="card"><div className="sub">Task {Math.min(g.step + (g.done ? 0 : 1), g.total)} / {g.total}</div><div className="stat">{last ? last.you.cum.toFixed(1) : '0.0'}</div><div className="sub">Your reward</div></div>
        <div className="card"><div className="sub">Agent</div><div className="stat">{last ? last.agent.cum.toFixed(1) : '0.0'}</div><div className="sub">{cfg.agent} reward</div></div>
        <div className="card"><div className="sub">Your accuracy</div><div className="stat">{last ? (last.you.accuracy * 100).toFixed(0) : 0}%</div><div className="sub">Agent: {last ? (last.agent.accuracy * 100).toFixed(0) : 0}%</div></div>
        <div className="card"><div className="sub">Human fatigue (you / agent)</div><div className="stat">{last ? last.you.fatigue.toFixed(2) : '0.00'} / {last ? last.agent.fatigue.toFixed(2) : '0.00'}</div></div>
      </div>
      {g.done ? <div className="card"><h3>Shift finished</h3><div className="stat" style={{ color: last.you.cum >= last.agent.cum ? '#1b9e77' : '#c0392b' }}>{last.you.cum >= last.agent.cum ? 'You beat the agent' : 'The agent wins'}</div><div className="sub">You {last.you.cum.toFixed(1)} · {cfg.agent} {last.agent.cum.toFixed(1)}</div></div> : t && <div className="grid g2">
        <div className="card"><h3>Incoming task</h3><Bar1 label="Complexity" v={t.complexity} color="#8b1e3f" /><Bar1 label="Urgency" v={t.urgency} color="#e0a24c" /><Bar1 label="Risk" v={t.risk} color="#c0392b" /><Bar1 label="AI confidence" v={t.ai_conf} color="#1b9e77" /><Bar1 label="Human fatigue" v={t.fatigue} color="#d95f02" /><Bar1 label="Queue backlog" v={t.queue} color="#4a6fa5" /></div>
        <div className="card"><h3>Your decision</h3><div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>{ACT.map((a, i) => <button key={a} className="btn" style={{ background: COL[i] }} onClick={() => act(i)}>{a}</button>)}</div>
          {last && <p className="sub" style={{ marginTop: 14 }}>Last task: you chose <b>{last.you.action}</b> ({last.you.correct ? 'correct' : 'error'}, {last.you.reward.toFixed(2)}). {cfg.agent} chose <b>{last.agent.action}</b> ({last.agent.correct ? 'correct' : 'error'}, {last.agent.reward.toFixed(2)}).</p>}</div></div>}
      {hist.length > 1 && <div className="grid g2">
        <div className="card"><h3>Cumulative reward</h3><ResponsiveContainer width="100%" height={240}><LineChart data={hist}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="step" /><YAxis /><Tooltip /><Legend /><Line isAnimationActive={false} dataKey="You" stroke="#d95f02" dot={false} strokeWidth={2} /><Line isAnimationActive={false} dataKey="Agent" stroke="#8b1e3f" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div>
        <div className="card"><h3>Human fatigue</h3><ResponsiveContainer width="100%" height={240}><LineChart data={hist}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="step" /><YAxis domain={[0, 1]} /><Tooltip /><Legend /><Line isAnimationActive={false} dataKey="Your fatigue" stroke="#d95f02" dot={false} strokeWidth={2} /><Line isAnimationActive={false} dataKey="Agent fatigue" stroke="#8b1e3f" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div></div>}
    </>}
  </>)
}

export default function App() {
  const [tab, setTab] = useState(HP.get('tab') || 'Live demo'); const [meta, setMeta] = useState(null); const [data, setData] = useState(null); const [ds, setDs] = useState(HP.get('data') || 'synthetic')
  useEffect(() => { fetch('/api/meta').then(r => r.json()).then(setMeta) }, [])
  useEffect(() => { setData(null); fetch(`/api/results?data=${ds}`).then(r => r.json()).then(setData) }, [ds])
  const tabs = ['Live demo', 'Play vs agent', 'Results', 'Learning curves', 'Learned policy', 'Sensitivity', 'What-if task']
  return (<><header><h1>Adaptive Human-AI Task Delegation using Reinforcement Learning</h1><p>Who should handle this task, right now? Human, AI, or AI + Human Review · simulated humans and AI</p></header>
    <nav>{tabs.map(t => <button key={t} className={t === tab ? 'on' : ''} onClick={() => setTab(t)}>{t}</button>)}
      {meta?.have_cifar && <span className="dsel">Data source <select value={ds} onChange={e => setDs(e.target.value)}><option value="synthetic">Synthetic simulator</option><option value="cifar10h">CIFAR-10H (real data)</option></select></span>}</nav>
    {ds === 'cifar10h' && <div className="explain" style={{ margin: '10px 24px 0' }}>Real-data mode: AI confidence comes from a ResNet-18 trained on CIFAR-10 and human accuracy from CIFAR-10H annotator labels. Risk and urgency are assigned per class (an assumption). Here the gain over the best baseline is small and the 10% target is not met.</div>}
    <main>{!meta ? <div className="card">Connecting to API…</div> : <>
      {tab === 'Live demo' && <Live key={ds} meta={meta} ds={ds} />}{tab === 'Play vs agent' && <Play key={ds} meta={meta} ds={ds} />}{tab === 'Results' && <Results key={ds} data={data} ds={ds} />}{tab === 'Learning curves' && <Curves data={data} />}
      {tab === 'Learned policy' && <Policy ds={ds} />}{tab === 'Sensitivity' && <Sweeps data={data} ds={ds} />}{tab === 'What-if task' && <WhatIf ds={ds} />}</>}</main><footer><b>Developed by</b> Harshavardhan Kalla and Gajula Sujan Sagar &nbsp;·&nbsp; <b>Guided by</b> Dr. Bharath K P &nbsp;·&nbsp; Amrita Vishwa Vidyapeetham</footer></>)
}
