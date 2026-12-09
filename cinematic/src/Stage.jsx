import React, {Suspense, useEffect, useMemo, useRef, useState} from 'react';
import {Canvas, useFrame, useLoader, useThree} from '@react-three/fiber';
import {Box3, CatmullRomCurve3, Color, Object3D, SphereGeometry, Vector3, DoubleSide} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {movement, organs, pulse} from './science.mjs';

const origin = new Vector3();
const modelUrl = import.meta.env.BASE_URL + 'models/plates/';
const structure = {Chambers: 'Heart', Coronary: 'Heart', Aorta: 'Heart', Bronchi: 'Lungs'};
const vesselScale = .075;
const materials = {Coronary: '#d47757', Aorta: '#aa554d', Bronchi: '#c69d85'};

function Detail({active, onDetail}) {
  const {scene} = useLoader(GLTFLoader, modelUrl + active.toLowerCase() + '.glb',
    loader => loader.setMeshoptDecoder(MeshoptDecoder));
  useEffect(() => {
    onDetail({active, scene});
    return () => onDetail(null);
  }, [active, scene, onDetail]);
  return null;
}

function Camera({focus, coarse, reduced, chapter, command, metrics, pointer, cutaway, measurement, vesselCenter}) {
  const {camera, gl} = useThree();
  const controls = useRef(null);
  const transition = useRef(null);
  const offset = useMemo(() => new Vector3(), []);
  const target = useMemo(() => new Vector3(), []);
  useEffect(() => {
    const orbit = new OrbitControls(camera, gl.domElement);
    orbit.enablePan = false;
    orbit.enableZoom = false;
    orbit.enableDamping = !reduced;
    orbit.dampingFactor = .12;
    orbit.minDistance = .13;
    orbit.maxDistance = 7;
    const stop = () => { transition.current = null; };
    orbit.addEventListener('start', stop);
    controls.current = orbit;
    return () => orbit.dispose();
  }, [camera, gl, reduced]);
  useEffect(() => {
    const center = (chapter === 'vessel' ? vesselCenter : focus?.center ?? origin).clone();
    if (measurement === 'pressure' && chapter === 'heart') center.lerp(vesselCenter, .72);
    const lumen = chapter === 'vessel' && !cutaway;
    const distance = chapter === 'vessel' ? vesselScale * (cutaway ? 5.8 : 1.65)
      : focus ? Math.max(.26, focus.size * 1.95) : coarse ? 3.12 : 2.8;
    transition.current = {center: center.clone().add(new Vector3(0, 0, lumen ? -vesselScale : 0)),
      position: center.add(new Vector3(lumen ? 0 : distance * .16, lumen ? 0 : distance * .07, distance))};
  }, [focus, coarse, chapter, cutaway, measurement, reduced, vesselCenter]);
  useEffect(() => {
    const orbit = controls.current;
    if (!command || !orbit) return;
    transition.current = null;
    offset.copy(camera.position).sub(orbit.target);
    if (command.action === 'zoomIn' || command.action === 'zoomOut') {
      const scale = command.action === 'zoomIn' ? .78 : 1.27;
      offset.setLength(Math.min(7, Math.max(.13, offset.length() * scale)));
    } else {
      offset.applyAxisAngle(new Vector3(0, 1, 0), command.action === 'left' ? -.28 : .28);
    }
    camera.position.copy(orbit.target).add(offset);
    orbit.update();
  }, [camera, command, offset]);
  useFrame(({clock}, delta) => {
    const orbit = controls.current;
    if (!orbit) return;
    if (transition.current) {
      const shot = transition.current;
      target.copy(shot.position);
      if (chapter === 'intro' && !reduced && !coarse) {
        target.x += pointer.current.x * .09 + Math.sin(clock.getElapsedTime() * .38) * .045;
        target.y += pointer.current.y * .06;
      }
      const weight = reduced ? 1 : 1 - Math.exp(-6 * delta);
      orbit.target.lerp(shot.center, weight);
      camera.position.lerp(target, weight);
      if (chapter !== 'intro' && camera.position.distanceTo(target) < .001) transition.current = null;
    }
    camera.filmOffset = coarse ? 0 : chapter === 'vessel' && !cutaway ? 0 : -6.5;
    camera.updateProjectionMatrix();
    if (coarse) {
      camera.projectionMatrix.elements[9] = -.43;
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    }
    orbit.update();
    metrics.current.camera = camera.position.toArray().map(n => n.toFixed(3)).join(',');
  });
  return null;
}

function Human({active, layers, animate, bpm, respiration, chapter, onSelect, onReady, onHover, label, anchor, outflowAnchor, metrics, detailScene, ecg, chambers, chestPain}) {
  const {scene} = useLoader(GLTFLoader, modelUrl + 'atlas.glb', loader => loader.setMeshoptDecoder(MeshoptDecoder));
  const meshes = useRef({});
  const body = useRef(null);
  const phase = useRef({heart: 0, lungs: 0});
  const point = useMemo(() => new Vector3(), []);
  const amplitude = useRef({value: 0});
  const makeNodes = source => {
    source.updateMatrixWorld(true);
    const nodes = [];
    source.traverse(object => {
      if (!object.isMesh) return;
      const geometry = object.geometry.clone().applyMatrix4(object.matrixWorld);
      const bounds = new Box3().setFromBufferAttribute(geometry.attributes.position);
      nodes.push({geometry, key: object.name, center: bounds.getCenter(new Vector3()),
                  size: bounds.getSize(new Vector3()).length()});
    });
    return nodes;
  };
  const overview = useMemo(() => makeNodes(scene), [scene]);
  const detail = useMemo(() => detailScene ? makeNodes(detailScene) : [], [detailScene]);
  const data = detail.length && chapter !== 'atlas' ? detail : overview;
  useEffect(() => {
    onReady(Object.fromEntries(overview.map(node => [node.key, node])));
    return () => overview.forEach(node => node.geometry.dispose());
  }, [overview, onReady]);
  useEffect(() => () => detail.forEach(node => node.geometry.dispose()), [detail]);
  const deform = useMemo(() => {
    const center = overview.find(node => node.key === 'Heart').center;
    return shader => {
      shader.uniforms.beat = amplitude.current;
      shader.uniforms.heartCenter = {value: center};
      shader.vertexShader = 'uniform float beat; uniform vec3 heartCenter;\n' + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', `
        #include <begin_vertex>
        vec3 delta = transformed - heartCenter;
        float apex = clamp(.48 - delta.y * 9., .12, 1.);
        transformed.xz -= delta.xz * beat * apex * .11;
        transformed.y += beat * apex * .007;
        transformed.z += delta.x * beat * apex * .065;
      `);
    };
  }, [overview]);
  useFrame(({camera}, delta) => {
    phase.current.heart = movement(phase.current.heart, delta, animate, bpm);
    phase.current.lungs = movement(phase.current.lungs, delta, animate, respiration);
    metrics.current.heartPhase = phase.current.heart;
    const aorta = overview.find(node => node.key === 'Aorta');
    body.current.visible = chapter !== 'vessel' || camera.position.distanceTo(aorta.center) > .48;
    amplitude.current.value = animate ? pulse(phase.current.heart) : 0;
    if (chapter === 'heart' && ecg.current) drawECG(ecg.current, phase.current.heart);
    const lung = data.find(node => node.key === 'Lungs');
    if (lung) {
      const swell = animate ? (1 - Math.cos(phase.current.lungs * Math.PI * 2)) / 2 : 0;
      for (const key of ['Lungs', 'Bronchi']) {
        const mesh = meshes.current[key];
        if (!mesh) continue;
        mesh.scale.set(1 + .045 * swell, 1 + .073 * swell, 1 + .062 * swell);
        mesh.position.copy(lung.center).sub(point.copy(lung.center).multiply(mesh.scale));
      }
    }
    const node = data.find(item => item.key === active);
    if (!node || chapter === 'vessel') return;
    const annotations = [[anchor.current, false], [outflowAnchor.current, true]];
    for (const [element, outflow] of annotations) {
      if (!element) continue;
      point.copy(node.center);
      if (outflow) point.copy(aorta.center);
      point.project(camera);
      const visible = Math.abs(point.x) < .93 && Math.abs(point.y) < .88 && point.z < 1;
      element.style.visibility = visible || element.dataset.editing === 'true' ? 'visible' : 'hidden';
      element.style.left = `${(point.x + 1) * 50}%`;
      element.style.top = `${(1 - point.y) * 50}%`;
    }
  });
  return <group ref={body}>
    {data.map(({key, geometry}) => {
      const parent = structure[key] || key;
      const organ = organs[parent];
      const focused = active && chapter !== 'atlas';
      const visible = focused ? parent === active : organ ? layers.organs || active === parent : layers[key];
      const modeVisible = key !== 'Chambers' || (chapter === 'heart' && chambers);
      if (!visible || !modeVisible || (key === 'Heart' && detail.length && chambers && chapter === 'heart')) return null;
      const opacity = key === 'Lungs' && active === 'Lungs' ? .32 : organ ? 1
        : key === 'Skin' ? .16 : .34;
      return <mesh key={key} geometry={geometry} ref={value => { meshes.current[key] = value; }}
        renderOrder={key === 'Skin' ? 3 : organ ? 1 : 2}
        onPointerOver={organ ? event => { event.stopPropagation(); onHover(organ.name); } : undefined}
        onPointerOut={organ ? () => onHover(null) : undefined}
        onClick={organ ? event => { event.stopPropagation(); if (event.delta < 5) onSelect(parent); } : undefined}>
        <meshStandardMaterial color={materials[key] ?? organ?.color ?? (key === 'Skin' ? '#b88c81' : '#e0c3a9')}
          roughness={organ ? .46 : .7} opacity={opacity} transparent={opacity < 1} depthWrite={opacity === 1}
          emissive={active === parent ? '#37100e' : '#000000'} emissiveIntensity={.25}
          onBeforeCompile={parent === 'Heart' && key !== 'Aorta' ? deform : undefined}/>
      </mesh>;
    })}
    {chapter === 'heart' && chestPain !== 'Asymptomatic' && overview.find(node => node.key === 'Heart') &&
      <mesh position={overview.find(node => node.key === 'Heart').center.clone().add(new Vector3(0, .012, .115))}>
        <ringGeometry args={[.045, .052, 52]}/>
        <meshBasicMaterial color="#ffd1b0" opacity={.65} transparent depthTest={false} side={DoubleSide}/>
      </mesh>}
  </group>;
}

function drawECG(canvas, phase) {
  const ctx = canvas.getContext('2d');
  const {width, height} = canvas;
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = '#eeb599';
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let x = 0; x < width; x++) {
    const t = (phase + (x / width - 1) * 2 + 2) % 1;
    const spike = (center, spread) => Math.exp(-((t - center) ** 2) / spread);
    const signal = .11 * spike(.22,.002) - .18 * spike(.39,.0003)
      + .8 * spike(.42,.00021) - .25 * spike(.46,.0004) + .2 * spike(.69,.006);
    const y = height * (.65 - .64 * signal);
    if (x) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
  }
  ctx.stroke();
}

const wall = {
  vertexShader: `varying vec2 vUv;
    void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
  fragmentShader: `varying vec2 vUv; uniform float wave; uniform float amplitude;
    void main() {
      float strands = .5 + .5*sin(vUv.x*145. + sin(vUv.y*15.)*2.);
      float ring = pow(.5 + .5*cos(vUv.y*30. - wave), 6.);
      vec3 color = mix(vec3(.13,.028,.038), vec3(.48,.13,.14), .18 + strands*.17 + ring*amplitude);
      gl_FragColor = vec4(color,1.);
      #include <colorspace_fragment>
    }`,
};

function Vessel({bpm, pressure, animate, coarse, cutaway, vesselCenter}) {
  const count = coarse ? 80 : 155;
  const mesh = useRef(null);
  const wavePhase = useRef(0);
  const uniforms = useMemo(() => ({wave: {value: 0}, amplitude: {value: .3}}), []);
  const dummy = useMemo(() => new Object3D(), []);
  const cells = useMemo(() => Array.from({length: count}, (_, i) => ({
    x: (i * .41421356) % 1, angle: i * 2.39996, radius: .55 * Math.sqrt((i * .7517) % 1),
    size: .068 + i % 9 * .004,
  })), [count]);
  const elapsed = useRef(0);
  const cellColor = useMemo(() => new Color(), []);
  const cellGeometry = useMemo(() => {
    const geometry = new SphereGeometry(1, 12, 8);
    const position = geometry.attributes.position;
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i);
      const y = position.getY(i);
      const rim = Math.min(1, (x*x + y*y) * 1.8);
      position.setZ(i, position.getZ(i) * (.3 + .7 * rim));
    }
    geometry.computeVertexNormals();
    return geometry;
  }, []);
  useEffect(() => () => cellGeometry.dispose(), [cellGeometry]);
  useEffect(() => {
    for (let i = 0; i < count; i++) mesh.current.setColorAt(i, cellColor.set(i % 4 ? '#c45153' : '#f48677'));
    mesh.current.instanceColor.needsUpdate = true;
  }, [count, cellColor]);
  useFrame((_, dt) => {
    if (animate) elapsed.current += dt;
    wavePhase.current = movement(wavePhase.current, dt, animate, bpm);
    uniforms.wave.value = wavePhase.current * Math.PI * 2;
    uniforms.amplitude.value = (pressure - 65) / 160;
    const distance = elapsed.current * (.1 + (pressure - 80) / 850);
    cells.forEach(({x, angle, radius, size}, index) => {
      dummy.position.set(Math.cos(angle) * radius, Math.sin(angle) * radius, ((x + distance) % 1 - .5) * 3.6);
      dummy.rotation.set(angle + elapsed.current * .5, angle * .8, elapsed.current * .2);
      dummy.scale.set(size, size, size * .46);
      dummy.updateMatrix();
      mesh.current.setMatrixAt(index, dummy.matrix);
    });
    mesh.current.instanceMatrix.needsUpdate = true;
  });
  return <group position={vesselCenter} scale={vesselScale} rotation={cutaway ? [0, .28, -.17] : undefined}>
    <mesh rotation={[Math.PI / 2, 0, 0]}>
      <cylinderGeometry args={[.68, .68, 3.65, 56, 12, true, cutaway ? Math.PI * .27 : 0, cutaway ? Math.PI * 1.3 : Math.PI * 2]}/>
      <shaderMaterial {...wall} uniforms={uniforms} side={2}/>
    </mesh>
    {cutaway && [-1.825, 1.825].map(z => <mesh key={z} position={[0,0,z]}>
      <torusGeometry args={[.66,.06,10,64,Math.PI*1.3]}/><meshStandardMaterial color="#a04849" roughness={.52}/>
    </mesh>)}
    <instancedMesh ref={mesh} args={[cellGeometry, undefined, count]} frustumCulled={false}>
      <meshLambertMaterial color="#ffffff"/>
    </instancedMesh>
  </group>;
}

function Sample({metrics, host, animate}) {
  const {gl, setDpr} = useThree();
  const report = useRef({elapsed: 0, frames: 0, slowWindows: 0});
  useFrame((_, dt) => {
    const counters = report.current;
    counters.elapsed += dt;
    counters.frames++;
    const el = host.current;
    if (!el || counters.elapsed < .35) return;
    el.dataset.camera = metrics.current.camera;
    el.dataset.phase = String(metrics.current.heartPhase ?? 0);
    const fps = counters.frames / counters.elapsed;
    counters.slowWindows = fps < 25 ? counters.slowWindows + 1 : 0;
    const current = gl.getPixelRatio();
    const floor = el.dataset.scene === 'vessel' ? .48 : .6;
    if (counters.slowWindows >= 3 && current > floor) {
      setDpr(Math.max(floor, current * .8));
      counters.slowWindows = 0;
    }
    el.dataset.fps = fps.toFixed(1);
    el.dataset.dpr = gl.getPixelRatio().toFixed(2);
    el.dataset.triangles = String(gl.info.render.triangles);
    el.dataset.geometries = String(gl.info.memory.geometries);
    el.dataset.animated = String(animate);
    counters.frames = 0;
    counters.elapsed = 0;
  });
  return null;
}

export default function Stage(props) {
  const {chapter, active, label, coarse, reduced, paused} = props;
  const [detail, onDetail] = useState(null);
  const ecg = useRef(null);
  const [nodes, setNodes] = useState(null);
  const anchor = useRef(null);
  const outflowAnchor = useRef(null);
  const host = useRef(null);
  const metrics = useRef({});
  const animate = !paused && !reduced && chapter !== 'lab';
  const vesselCenter = nodes?.Aorta?.center ?? origin;
  const focus = chapter !== 'vessel' && active ? nodes?.[active] : null;
  function editAnchor(key, text, ref, outflow = false) {
    return <div className={outflow ? 'anchor outflow-anchor' : 'anchor'} ref={ref}>
      <input type="text" aria-label={outflow ? 'Edit anchored outflow label' : 'Edit anchored organ label'}
        value={text} maxLength={38} onChange={e => props.rename(key, e.target.value)}
        onFocus={e => {
          e.currentTarget.parentElement.dataset.editing = 'true';
          props.setMeasurement(outflow ? 'pressure' : 'organ');
        }} onBlur={e => { delete e.currentTarget.parentElement.dataset.editing; }}
        onKeyDown={e => { if (e.key === 'Enter' || e.key === 'Escape') e.currentTarget.blur(); }}/>
    </div>;
  }
  return <div className="stage" ref={host} data-ready={Boolean(nodes)} data-detail={detail?.active === active ? active : undefined} data-scene={chapter} data-organ={active || 'overview'}>
    <Canvas dpr={[1, coarse ? 1.2 : 1.55]} camera={{position:[.4,.12,3], fov:39, near:.002, far:30}}
      gl={{antialias: false, powerPreference: 'default'}} role="region" aria-label="Interactive anatomy canvas"
      onCreated={({gl}) => gl.domElement.addEventListener('webglcontextlost', props.onLost, {once: true})}>
      <ambientLight intensity={.59}/>
      <directionalLight position={[3,5,5]} color="#ffe3cc" intensity={3.35}/>
      <directionalLight position={[-4,1,-3]} color="#8ebabb" intensity={2.7}/>
      <directionalLight position={[0,-2,3]} color="#ad4443" intensity={.72}/>
      <Camera {...props} vesselCenter={vesselCenter} focus={focus} metrics={metrics}/>
      {active && chapter !== 'atlas' && <Suspense fallback={null}><Detail key={active} active={active} onDetail={onDetail}/></Suspense>}
      <Human {...props} detailScene={detail && detail.active === active ? detail.scene : null} ecg={ecg} animate={animate} onReady={setNodes} anchor={anchor} outflowAnchor={outflowAnchor} metrics={metrics}/>
      {chapter === 'vessel' && <Vessel {...props} vesselCenter={vesselCenter} animate={animate} pressure={label.pressure}/>}
      <Sample metrics={metrics} host={host} animate={animate}/>
    </Canvas>
    {active && chapter !== 'vessel' && editAnchor(active, label.name, anchor)}
    {chapter === 'heart' && <figure className="ecg"><figcaption>Schematic ECG · {props.bpm} BPM</figcaption>
      <canvas ref={ecg} width="260" height="54" aria-label="Illustrative ECG synchronized with the heart rate"/></figure>}
    {chapter === 'heart' && editAnchor('outflow', label.outflow, outflowAnchor, true)}
  </div>;
}
