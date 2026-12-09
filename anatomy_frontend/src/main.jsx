import React, {lazy, Suspense, useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Streamlit} from 'streamlit-component-lib';
import {organs} from './organs';
import './style.css';

const Body = lazy(() => import('./Body.jsx'));
const organKeys = Object.keys(organs);
const categories = [
  ['Asymptomatic', 'No chest discomfort in this fictional scenario.'],
  ['Typical Angina', 'A teaching category based on a pattern of features.'],
  ['Atypical Angina', 'A teaching category for a different feature pattern.'],
  ['Non-Anginal', 'A teaching category for a pattern with fewer anginal features.'],
];
const metrics = [
  ['bp', 'Resting systolic pressure', 'mmHg', 80, 200],
  ['hr', 'Resting heart rate', 'bpm', 40, 200],
  ['chol', 'Cholesterol', 'mg/dL', 100, 400],
];

class RenderBoundary extends React.Component {
  state = {failed: false};
  static getDerivedStateFromError() { return {failed: true}; }
  render() {
    return this.state.failed
      ? <div className="stage-message">The 3D viewer is unavailable. Continue with the organ list.</div>
      : this.props.children;
  }
}

function webGLAvailable() {
  try {
    const test = document.createElement('canvas').getContext('webgl2');
    if (!test) return false;
    test.getExtension('WEBGL_lose_context')?.loseContext();
    return true;
  } catch { return false; }
}

function Studio({moduleName, allowWebgl = true}) {
  const [active, setActive] = useState(moduleName || 'Heart');
  const [isolated, setIsolated] = useState(!!moduleName);
  const [hovered, setHover] = useState(null);
  const [command, setCommand] = useState(null);
  const [labels, setLabels] = useState({});
  const [rate, setRate] = useState(75);
  const [pressure, setPressure] = useState(120);
  const [animate, setAnimate] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const studio = useRef(null);
  const name = labels[active]?.trim() || organs[active].name;
  useEffect(() => {
    const changed = () => setFullscreen(document.fullscreenElement === studio.current);
    document.addEventListener('fullscreenchange', changed);
    return () => document.removeEventListener('fullscreenchange', changed);
  }, []);
  async function toggleFullscreen() {
    if (fullscreen) await document.exitFullscreen();
    else if (expanded) setExpanded(false);
    else {
      try {
        await studio.current.requestFullscreen();
      } catch {
        setExpanded(true);
      }
    }
  }
  const [webgl] = useState(() => allowWebgl && webGLAvailable());
  const [reduced, setReduced] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches);
  const focus = organs[hovered || active];
  useEffect(() => {
    const query = matchMedia('(prefers-reduced-motion: reduce)');
    const changed = () => setReduced(query.matches);
    query.addEventListener('change', changed);
    return () => query.removeEventListener('change', changed);
  }, []);
  const choose = key => { setActive(key); setIsolated(true); };
  const move = action => {
    if (action === 'reset') setIsolated(false);
    setCommand({action});
  };
  const keyboard = e => {
    if (e.target !== e.currentTarget) return;
    const actions = {ArrowLeft:'left', ArrowRight:'right', '+':'in', '-':'out', Home:'reset'};
    if (actions[e.key]) { e.preventDefault(); move(actions[e.key]); }
  };
  return <div ref={studio} className={`studio ${moduleName ? 'compact' : ''} ${expanded ? 'expanded' : ''}`}>
    <section className="stage" tabIndex={0} aria-label="Anatomy model. Arrow keys rotate. Plus or minus zoom. Home resets."
      onKeyDown={keyboard}>
      <div className="stage-top"><span>Human atlas</span><span>{isolated ? 'Isolated view' : 'Anterior overview'}</span></div>
      {webgl ? <RenderBoundary><Suspense fallback={<div className="stage-message" role="status">Loading anatomical meshes…</div>}>
        <Body {...{active, isolated, hovered, reduced, command, rate, animate, name}} onHover={setHover} onChoose={choose}/>
      </Suspense></RenderBoundary> : <div className="stage-message">
        <div><strong>3D viewing is unavailable</strong><p>Explore the organ descriptions and open any educational module.</p></div>
      </div>}
      <div className="stage-bottom">
        {hovered && <span role="tooltip">{organs[hovered].name}</span>}
        {webgl && <div className="view-actions" aria-label="Camera controls">
          <button onClick={() => move('out')} aria-label="Zoom out">−</button>
          <button onClick={() => move('in')} aria-label="Zoom in">+</button>
          <button onClick={() => move('reset')}>Reset view</button>
          <button onClick={toggleFullscreen}>{fullscreen || expanded ? 'Exit expanded view' : 'Full screen'}</button>
        </div>}
      </div>
    </section>
    <aside className="panel">
      <h2>Explore anatomy</h2>
      <div className="organ-list" aria-label="Organs">
        {organKeys.map(key => <button key={key} aria-pressed={key === active}
          onClick={() => choose(key)} onMouseEnter={() => setHover(key)} onMouseLeave={() => setHover(null)}>
          <span className="swatch" style={{'--color':organs[key].color}}/>{organs[key].name}
        </button>)}
      </div>
      <section className="description" aria-live="polite"><h3>{focus.name}</h3><p>{focus.detail}</p></section>
      <button className="primary" onClick={() => Streamlit.setComponentValue({module: active, nonce: Date.now()})}>
        Open {active.toLowerCase()} module
      </button>
      {webgl && <details className="atlas-settings">
        <summary>Labels and physiological illustrations</summary>
        <label>Label for {organs[active].name}
          <input value={labels[active] ?? organs[active].name} maxLength={40}
            onChange={event => setLabels({...labels, [active]: event.target.value})}/>
        </label>
        <label><input type="checkbox" checked={animate}
          onChange={event => setAnimate(event.target.checked)}/> Animate heart and lungs</label>
        <label>Illustrative heart rate <output>{rate} bpm</output>
          <input type="range" aria-label="Illustrative heart rate" min="40" max="200" value={rate} onChange={event => setRate(Number(event.target.value))}/>
        </label>
        <label>Illustrative systolic pressure <output>{pressure} mmHg</output>
          <input type="range" aria-label="Illustrative systolic pressure" min="80" max="200" value={pressure}
            onChange={event => setPressure(Number(event.target.value))}/>
        </label>
        <meter min="80" max="200" value={pressure} aria-label="Fictional systolic pressure"/>
        <p>Educational illustrations use fictional inputs and a fixed breathing cadence.</p>
      </details>}
      <p className="credit">BodyParts3D · DBCLS · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a></p>
    </aside>
  </div>;
}

function ChestIllustration() {
  const canvas = useRef(null);
  useEffect(() => {
    const ctx = canvas.current.getContext('2d');
    ctx.scale(2, 2);
    ctx.strokeStyle = '#88a6ba';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(16, 4); ctx.bezierCurveTo(13, 13, 2, 9, 2, 20);
    ctx.lineTo(5, 35); ctx.moveTo(28, 4); ctx.bezierCurveTo(31, 13, 42, 9, 42, 20);
    ctx.lineTo(39, 35); ctx.moveTo(22, 10); ctx.lineTo(22, 32);
    ctx.stroke();
    for (const y of [16, 22, 28]) {
      ctx.beginPath(); ctx.moveTo(10, y); ctx.quadraticCurveTo(15, y + 5, 22, y + 4);
      ctx.quadraticCurveTo(30, y + 5, 34, y); ctx.stroke();
    }
  }, []);
  return <canvas width="88" height="72" aria-hidden="true" ref={canvas} className="chest"/>;
}

function Trace({rate}) {
  const canvas = useRef(null);
  useEffect(() => {
    const ctx = canvas.current.getContext('2d');
    ctx.clearRect(0,0,640,84);
    ctx.strokeStyle = '#254456';
    ctx.lineWidth = 1;
    for (let x=0;x<640;x+=20) { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,84); ctx.stroke(); }
    for (let y=0;y<84;y+=14) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(640,y); ctx.stroke(); }
    ctx.strokeStyle = '#80d9de';
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(0,45);
    const period = 6600 / rate;
    for (let start = 0; start < 640; start += period) {
      [[.04,45],[.16,39],[.25,45],[.37,45],[.43,51],[.48,14],[.52,63],[.58,45],[.71,45],[.8,34],[.92,45],[1,45]]
        .forEach(([x,y]) => ctx.lineTo(start + period*x,y));
    }
    ctx.stroke();
  }, [rate]);
  return <canvas className="trace" width="640" height="84" ref={canvas} role="img"
    aria-label="Illustrative ECG waveform generated from fictional rate only"/>;
}

function Vitals({values}) {
  const [state, setState] = useState(values);
  const [applied, setApplied] = useState(false);
  function update(key, value) { setState(current => ({...current, [key]: value})); setApplied(false); }
  return <section className="vitals">
    <div className="vitals-title"><h2>Cardiovascular controls</h2><p>Fictional measurements for the worksheet</p></div>
    <div className="metric-grid">{metrics.map(([key,label,unit,min,max]) => (
      <label className="metric" key={key}>
        <span className="metric-label">{label}</span>
        <div className="gauge" style={{'--progress':(state[key]-min)/(max-min)*76+'%'}}>
          <span><strong>{state[key]}</strong><small>{unit}</small></span>
        </div>
        <input aria-label={label} type="range" min={min} max={max} value={state[key]}
          onChange={event => update(key,Number(event.target.value))}/>
      </label>
    ))}</div>
    <div className="readout"><span><i className="signal-dot" style={{'--beat':`${60/state.hr}s`}} aria-hidden="true"/>Simulated ECG · illustrative waveform</span><Trace rate={state.hr}/></div>
    <fieldset><legend>Chest discomfort scenario</legend>
      <p>The illustration gives chest anatomy context. Discomfort location alone cannot identify an angina category.</p>
      <div className="scenarios">{categories.map(([value,detail]) => (
        <label key={value} className={state.cp === value ? 'scenario selected' : 'scenario'}>
          <input type="radio" name="category" checked={state.cp === value} onChange={() => update('cp', value)}/>
          <ChestIllustration/><span><strong>{value}</strong><small>{detail}</small></span>
        </label>
      ))}</div>
    </fieldset>
    <button className="primary" onClick={() => {
      Streamlit.setComponentValue({...state, nonce: Date.now()}); setApplied(true);
    }}>Apply to worksheet</button>
    {applied && <span role="status" className="applied">Applied to worksheet</span>}
  </section>;
}

function App() {
  const [args, setArgs] = useState(null);
  useEffect(() => {
    const receive = event => setArgs(event.detail.args);
    Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, receive);
    Streamlit.setComponentReady();
    const observer = new ResizeObserver(() => Streamlit.setFrameHeight(document.documentElement.scrollHeight));
    observer.observe(document.getElementById('root'));
    return () => { observer.disconnect(); Streamlit.events.removeEventListener(Streamlit.RENDER_EVENT,receive); };
  }, []);
  if (!args) return null;
  return args.mode === 'vitals' ? <Vitals values={args.values}/> :
    <Studio key={args.module_name || 'atlas'} moduleName={args.module_name} allowWebgl={args.allow_webgl}/>;
}

createRoot(document.getElementById('root')).render(<App/>);
