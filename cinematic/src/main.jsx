import React, {Component, lazy, Suspense, useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {chapters, organs, secondsPerCycle} from './science.mjs';
import './style.css';

const Stage = lazy(() => import('./Stage.jsx'));
const Research = lazy(() => import('./Research.jsx'));
const educationalOrgans = ['Brain', 'Liver', 'Kidney', 'Diabetes'];

function useMedia(query) {
  const [matches, setMatches] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const media = matchMedia(query);
    const update = () => setMatches(media.matches);
    media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, [query]);
  return matches;
}

function supported() {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    return Boolean(gl);
  } catch {
    return false;
  }
}

class RenderBoundary extends Component {
  state = {failed: false};
  static getDerivedStateFromError() { return {failed: true}; }
  render() { return this.state.failed ? <Fallback/> : this.props.children; }
}

function Fallback() {
  return <div className="fallback" role="status">
    <div className="fallback-mark" aria-hidden="true">✧</div>
    <strong>3D rendering unavailable</strong>
    <span>Explore the anatomy and research with the text controls.</span>
  </div>;
}

function Range({name, value, unit, min, max, setValue}) {
  return <label className="range">
    <span>{name}</span><output>{value} <small>{unit}</small></output>
    <input aria-label={name} type="range" {...{min, max, value}} onChange={e => setValue(Number(e.target.value))}/>
  </label>;
}

function App() {
  const reduced = useMedia('(prefers-reduced-motion: reduce)');
  const coarse = useMedia('(max-width: 780px), (pointer: coarse)');
  const [webgl, setWebgl] = useState(supported);
  const [chapter, setChapter] = useState('intro');
  const [atlas, setAtlas] = useState(null);
  const [system, setSystem] = useState('Brain');
  const [layers, setLayers] = useState({Skin: true, Skeleton: true, organs: true});
  const [labels, setLabels] = useState({});
  const [command, setCommand] = useState(null);
  const [bpm, setBpm] = useState(72);
  const [pressure, setPressure] = useState(118);
  const [cholesterol, setCholesterol] = useState(185);
  const [respiration, setRespiration] = useState(14);
  const [paused, setPaused] = useState(false);
  const [hover, setHover] = useState(null);
  const [nearLab, setNearLab] = useState(false);
  const pointer = useRef({x: 0, y: 0});
  const active = {atlas, heart: 'Heart', lungs: 'Lungs', organs: system}[chapter];
  const label = {
    name: labels[active]?.trim() || organs[active]?.name,
    outflow: labels.outflow?.trim() || 'Schematic aortic outflow',
    pressure,
  };
  const move = action => setCommand({action});
  useEffect(() => {
    let frame = 0;
    const check = () => {
      frame = 0;
      const anchor = innerHeight * .53;
      const visible = chapters.find(([id]) => {
        const rect = document.getElementById(id).getBoundingClientRect();
        return rect.top <= anchor && rect.bottom > anchor;
      });
      const lab = document.getElementById('lab').getBoundingClientRect();
      if (lab.top < innerHeight * 2) setNearLab(true);
      if (visible && !document.activeElement?.matches('input[type=text], textarea, [contenteditable=true]')) {
        setChapter(visible[0]);
      }
    };
    const request = () => { if (!frame) frame = requestAnimationFrame(check); };
    addEventListener('scroll', request, {passive:true});
    addEventListener('resize', request);
    addEventListener('focusout', request);
    request();
    return () => {
      removeEventListener('scroll', request);
      removeEventListener('resize', request);
      removeEventListener('focusout', request);
      cancelAnimationFrame(frame);
    };
  }, []);
  function choose(key) {
    if (chapter === 'atlas') setAtlas(key);
    else if (chapter === 'organs' && educationalOrgans.includes(key)) setSystem(key);
    else if (chapter === 'intro') {
      setAtlas(key);
      document.getElementById('atlas').scrollIntoView();
    }
  }
  function labelEditor(organ, title = 'Anatomy label', initial = organs[organ]?.name) {
    return <label className="field">{title}
      <input type="text" value={labels[organ] ?? initial} maxLength={38}
        onChange={event => setLabels(previous => ({...previous, [organ]: event.target.value}))}/>
    </label>;
  }
  function organButtons(keys, selection, select) {
    return <div className="segments" aria-label="Select an organ">
      {keys.map(key => <button key={key} aria-pressed={selection === key} onClick={() => select(key)}>{organs[key].name}</button>)}
    </div>;
  }
  const keyboard = event => {
    const actions = {ArrowLeft:'left', ArrowRight:'right', '+':'zoomIn', '-':'zoomOut'};
    if (event.target === event.currentTarget && actions[event.key]) {
      event.preventDefault();
      move(actions[event.key]);
    }
  };
  return <>
    <a className="skip" href="#atlas">Skip to anatomy</a>
    <header className="masthead">
      <a className="brand" href="#intro"><span className="brand-mark" aria-hidden="true">✧</span> FUTURE<span>HEALTH</span></a>
      <nav aria-label="Main navigation">
        <a href="#atlas">Anatomy</a>
        <a href="#heart">Physiology</a>
        <a className="lab-link" href="#lab">Research lab</a>
      </nav>
    </header>
    <main>
      <div className="experience">
        <div className="visual" data-view={chapter} onPointerMove={e => {
          pointer.current = {x: (e.clientX / innerWidth - .5) * 2, y: (.5 - e.clientY / innerHeight) * 2};
        }}>
          <div className="stage-art" aria-hidden="true"><div className="orbit outer"/><div className="orbit inner"/><div className="axis"/></div>
          <div className="viewbox" tabIndex={webgl ? 0 : undefined} onKeyDown={keyboard}
            aria-label="3D view. Arrow keys rotate. Plus and minus zoom.">
            {webgl && chapter !== 'lab' ? <RenderBoundary><Suspense fallback={null}>
              <Stage {...{chapter, active, layers, bpm, respiration, label, coarse, reduced, paused, command, pointer}}
                onHover={setHover} onSelect={choose} onLost={() => setWebgl(false)}/>
            </Suspense></RenderBoundary> : <Fallback/>}
            {hover && chapter === 'atlas' && <span className="hover-name" role="status">{hover}</span>}
          </div>
          <div className="coordinates" aria-hidden="true">
            <span>{chapter === 'vessel' ? 'ARTERIAL CUTAWAY' : 'BODY PARTS 3D'}</span>
            <span>{chapter === 'vessel' ? 'FLOW TOWARD VIEWER' : active ? label.name.toUpperCase() : 'ANTERIOR STUDY'}</span>
          </div>
        </div>
        <section id="intro" className="scene intro" aria-labelledby="intro-title">
          <div className="copy">
            <p className="eyebrow"><i/> INTERACTIVE HUMAN ATLAS</p>
            <h1 id="intro-title">Explore the<br/>Human <em>Within.</em></h1>
            <p className="lede">From the architecture of the body to the motion of a single blood cell.</p>
            <a className="action" href="#atlas">Explore anatomy</a>
          </div>
          <div className="intro-footer"><span>HUMAN ANATOMY & PHYSIOLOGY</span><a href="#atlas">Scroll to explore</a></div>
        </section>
        <section id="atlas" className="scene" aria-labelledby="atlas-title">
          <div className="copy">
            <p className="eyebrow">THE HUMAN ATLAS</p>
            <h2 id="atlas-title">Form &amp; function</h2>
            <p>{atlas ? organs[atlas].detail : 'Rotate the body, reveal its layers and follow each organ in place.'}</p>
            {organButtons(Object.keys(organs), atlas, setAtlas)}
            <fieldset className="layers"><legend>Anatomical layers</legend>
              {Object.entries({Skin:'Skin', Skeleton:'Skeleton', organs:'Organs'}).map(([key, name]) =>
                <label key={key}><input type="checkbox" checked={layers[key]}
                  onChange={e => setLayers({...layers, [key]: e.target.checked})}/>{name}</label>)}
            </fieldset>
            <div className="segments camera-controls">
              <button onClick={() => move('left')}>Rotate left</button>
              <button onClick={() => move('right')}>Rotate right</button>
              <button onClick={() => move('zoomIn')}>Zoom in</button>
              <button onClick={() => move('zoomOut')}>Zoom out</button>
              <button onClick={() => setAtlas(null)}>Whole body</button>
            </div>
          </div>
        </section>
        <section id="heart" className="scene" aria-labelledby="heart-title">
          <div className="copy">
            <p className="eyebrow">CARDIOVASCULAR SYSTEM</p>
            <h2 id="heart-title">The rhythm<br/>of circulation</h2>
            <p>Follow the heart’s contraction and a schematic outflow path.</p>
            {labelEditor('Heart')}
            {labelEditor('outflow', 'Outflow label', 'Schematic aortic outflow')}
            <Range name="Heart rate" value={bpm} unit="bpm" min={40} max={200} setValue={setBpm}/>
            <Range name="Resting systolic pressure" value={pressure} unit="mmHg" min={80} max={200} setValue={setPressure}/>
            <details><summary>Additional educational inputs</summary>
              <Range name="Cholesterol" value={cholesterol} unit="mg/dL" min={100} max={400} setValue={setCholesterol}/>
              <label className="field">Chest pain category
                <select defaultValue="Asymptomatic">{['Asymptomatic','Typical angina','Atypical angina','Non-anginal'].map(x => <option key={x}>{x}</option>)}</select>
              </label>
              <p className="note">These worksheet inputs describe a fictional scenario.</p>
            </details>
            <span className="note" data-cycle={secondsPerCycle(bpm)}>{secondsPerCycle(bpm).toFixed(2)} seconds per beat · educational illustration</span>
            <a className="text-link" href="#vessel">Enter the bloodstream</a>
          </div>
        </section>
        <section id="vessel" className="scene" aria-labelledby="vessel-title">
          <div className="copy">
            <p className="eyebrow">MICROSCOPIC VIEW</p>
            <h2 id="vessel-title">Inside<br/>an artery</h2>
            <p>Follow red blood cells down the cutaway. The pulse travels along the vessel wall in the direction of flow.</p>
            <Range name="Illustrative pressure" value={pressure} unit="mmHg" min={80} max={200} setValue={setPressure}/>
            <p className="note">Schematic particle motion. This illustration does not model fluid dynamics or patient outcomes.</p>
            <a className="text-link" href="#lungs">Continue to respiration</a>
          </div>
        </section>
        <section id="lungs" className="scene" aria-labelledby="lungs-title">
          <div className="copy">
            <p className="eyebrow">RESPIRATORY SYSTEM</p>
            <h2 id="lungs-title">The spaces<br/>we fill</h2>
            <p>{organs.Lungs.detail}</p>
            {labelEditor('Lungs')}
            <Range name="Respiratory rate" value={respiration} unit="breaths/min" min={6} max={35} setValue={setRespiration}/>
            <p className="note" data-breath-cycle={secondsPerCycle(respiration)}>{secondsPerCycle(respiration).toFixed(2)} seconds per breath · educational illustration</p>
          </div>
        </section>
        <section id="organs" className="scene" aria-labelledby="organs-title">
          <div className="copy">
            <p className="eyebrow">ORGAN SYSTEMS</p>
            <h2 id="organs-title">{organs[system].name}</h2>
            <p>{organs[system].detail}</p>
            {organButtons(educationalOrgans, system, setSystem)}
            {labelEditor(system)}
            <a className="text-link" href="#lab">Enter the research lab</a>
          </div>
        </section>
        <nav aria-label="Documentary chapters" className="chapter-nav">
          {chapters.map(([id, title]) => <a key={id} href={'#'+id} aria-current={chapter === id ? 'location' : undefined}
            aria-label={title} title={title}><span/></a>)}
        </nav>
        <button className="motion" aria-pressed={paused} onClick={() => setPaused(!paused)} disabled={reduced || !webgl}>
          {reduced ? 'Reduced motion' : paused ? 'Resume motion' : 'Pause motion'}
        </button>
      </div>
      <section id="lab" className="lab" aria-labelledby="lab-title">
        <p className="eyebrow">CSC 533 · UNIVERSITY OF ILLINOIS SPRINGFIELD</p>
        <h2 id="lab-title">Research lab</h2>
        <p className="lab-intro">Seven data mining modules. Verified findings from public healthcare datasets.</p>
        {nearLab && <Suspense fallback={<p role="status">Loading research modules…</p>}><Research/></Suspense>}
      </section>
    </main>
    <footer className="site-footer"><a className="brand" href="#intro">✧ FUTURE HEALTH</a>
      <span>Educational anatomy and retrospective research</span>
      <a href="https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html">BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International</a>
    </footer>
  </>;
}

createRoot(document.getElementById('root')).render(<App/>);
