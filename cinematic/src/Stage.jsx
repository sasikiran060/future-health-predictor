import React, {useEffect, useMemo, useRef, useState} from 'react';
import {Canvas, useFrame, useLoader, useThree} from '@react-three/fiber';
import {Box3, CatmullRomCurve3, Color, Object3D, SphereGeometry, Vector3} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {movement, organs, pulse} from './science.mjs';

const origin = new Vector3();
const outflowLocation = new Vector3(.025, .09, .018);
const modelUrl = import.meta.env.BASE_URL + 'models/anatomy.glb';

function Camera({focus, coarse, reduced, chapter, command, metrics, pointer}) {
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
    const center = focus?.center ?? origin;
    const distance = chapter === 'vessel' ? (coarse ? 5.8 : 5.2) : focus ? Math.max(.31, focus.size * 2.1) : coarse ? 3.12 : 2.8;
    transition.current = {center, position: center.clone().add(new Vector3(
      chapter === 'vessel' ? 2.6 : distance * .16, distance * .07, distance,
    )), distance};
  }, [focus, coarse, chapter, reduced]);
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
    orbit.update();
    metrics.current.camera = camera.position.toArray().map(n => n.toFixed(3)).join(',');
  });
  return null;
}

function Human({active, layers, animate, bpm, respiration, chapter, onSelect, onReady, onHover, label, anchor, outflowAnchor, metrics}) {
  const {scene} = useLoader(GLTFLoader, modelUrl, loader => loader.setMeshoptDecoder(MeshoptDecoder));
  const meshes = useRef({});
  const phase = useRef({heart: 0, lungs: 0});
  const point = useMemo(() => new Vector3(), []);
  const data = useMemo(() => {
    scene.updateMatrixWorld(true);
    const nodes = [];
    scene.traverse(object => {
      if (!object.isMesh) return;
      const geometry = object.geometry.clone().applyMatrix4(object.matrixWorld);
      const bounds = new Box3().setFromBufferAttribute(geometry.attributes.position);
      nodes.push({geometry, key: object.name, center: bounds.getCenter(new Vector3()),
                  size: bounds.getSize(new Vector3()).length()});
    });
    return nodes;
  }, [scene]);
  useEffect(() => {
    onReady(Object.fromEntries(data.map(node => [node.key, node])));
    return () => data.forEach(node => node.geometry.dispose());
  }, [data, onReady]);
  useFrame(({camera}, delta) => {
    phase.current.heart = movement(phase.current.heart, delta, animate, bpm);
    phase.current.lungs = movement(phase.current.lungs, delta, animate, respiration);
    metrics.current.heartPhase = phase.current.heart;
    for (const {key, center} of data) {
      const mesh = meshes.current[key];
      if (!mesh || (key !== 'Heart' && key !== 'Lungs')) continue;
      const scale = !animate ? 1 : key === 'Heart'
        ? 1 - .075 * pulse(phase.current.heart)
        : 1 + .075 * (1 - Math.cos(phase.current.lungs * Math.PI * 2)) / 2;
      mesh.scale.setScalar(scale);
      mesh.position.copy(center).multiplyScalar(1 - scale);
    }
    const node = data.find(item => item.key === active);
    if (!node || chapter === 'vessel') return;
    const annotations = [[anchor.current, false], [outflowAnchor.current, true]];
    for (const [element, outflow] of annotations) {
      if (!element) continue;
      point.copy(node.center);
      if (outflow) point.add(outflowLocation);
      point.project(camera);
      const visible = Math.abs(point.x) < .93 && Math.abs(point.y) < .88 && point.z < 1;
      element.style.visibility = visible ? 'visible' : 'hidden';
      element.style.left = `${(point.x + 1) * 50}%`;
      element.style.top = `${(1 - point.y) * 50}%`;
    }
  });
  return <group visible={chapter !== 'vessel'}>
    {data.map(({key, geometry}) => {
      const organ = organs[key];
      const visible = organ ? layers.organs || active === key : layers[key];
      if (!visible) return null;
      const opacity = organ ? active && active !== key ? .08 : 1 : key === 'Skin' ? (active ? .025 : .12) : active ? .08 : .55;
      return <mesh key={key} geometry={geometry} ref={value => { meshes.current[key] = value; }}
        renderOrder={key === 'Skin' ? 3 : organ ? 1 : 2}
        onPointerOver={organ ? event => { event.stopPropagation(); onHover(organ.name); } : undefined}
        onPointerOut={organ ? () => onHover(null) : undefined}
        onClick={organ ? event => { event.stopPropagation(); if (event.delta < 5) onSelect(key); } : undefined}>
        <meshStandardMaterial color={organ?.color ?? (key === 'Skin' ? '#b88c81' : '#e0c3a9')}
          roughness={organ ? .38 : .66} metalness={.03} opacity={opacity} transparent={opacity < 1}
          depthWrite={opacity === 1} emissive={active === key ? '#571a1a' : '#000000'} emissiveIntensity={.33}/>
      </mesh>;
    })}
    {chapter === 'heart' && data.some(item => item.key === 'Heart') &&
      <GreatVessels center={data.find(item => item.key === 'Heart').center}
        animate={animate} rate={bpm} pressure={label.pressure}/>}
  </group>;
}

function GreatVessels({center, animate, rate, pressure}) {
  const tracks = useMemo(() => [
    new CatmullRomCurve3([[.015,.015,.025],[.025,.09,.018],[.01,.135,-.005],[-.045,.128,-.025]].map(p => new Vector3(...p))),
    new CatmullRomCurve3([[-.015,.025,.014],[-.045,.065,.026],[-.095,.08,.018]].map(p => new Vector3(...p))),
  ], []);
  const marker = useRef(null);
  const phase = useRef(0);
  useFrame((_, delta) => {
    phase.current = movement(phase.current, delta, animate, rate);
    tracks[0].getPointAt(phase.current, marker.current.position);
    marker.current.scale.setScalar(.75 + (pressure - 80) / 240);
  });
  return <group position={center}>
    {tracks.map((path, index) => <mesh key={index}><tubeGeometry args={[path, 24, .009, 8, false]}/>
      <meshStandardMaterial color={index ? '#6e4456' : '#9a383b'} roughness={.35}/></mesh>)}
    <mesh ref={marker}><sphereGeometry args={[.012, 10, 8]}/>
      <meshBasicMaterial color="#f5a18d"/></mesh>
  </group>;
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

function Vessel({bpm, pressure, animate, coarse}) {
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
  return <group rotation={[0, .28, -.17]}>
    <mesh rotation={[Math.PI / 2, 0, 0]}>
      <cylinderGeometry args={[.68, .68, 3.65, 72, 54, true, Math.PI * .27, Math.PI * 1.3]}/>
      <shaderMaterial {...wall} uniforms={uniforms} side={2}/>
    </mesh>
    {[-1.825, 1.825].map(z => <mesh key={z} position={[0,0,z]}>
      <torusGeometry args={[.66,.06,10,64,Math.PI*1.3]}/><meshStandardMaterial color="#a04849" roughness={.52}/>
    </mesh>)}
    <instancedMesh ref={mesh} args={[cellGeometry, undefined, count]} frustumCulled={false}>
      <meshStandardMaterial color="#ffffff" roughness={.42}/>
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
    if (counters.slowWindows >= 3 && current > .6) {
      setDpr(Math.max(.6, current * .8));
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
  const [nodes, setNodes] = useState(null);
  const anchor = useRef(null);
  const outflowAnchor = useRef(null);
  const host = useRef(null);
  const metrics = useRef({});
  const animate = !paused && !reduced && chapter !== 'lab';
  const focus = chapter !== 'vessel' && active ? nodes?.[active] : null;
  return <div className="stage" ref={host} data-ready={Boolean(nodes)} data-scene={chapter} data-organ={active || 'overview'}>
    <Canvas dpr={[1, coarse ? 1.2 : 1.55]} camera={{position:[.4,.12,3], fov:39, near:.02, far:30}}
      gl={{antialias: false, powerPreference: 'default'}} aria-label="Interactive anatomy canvas"
      onCreated={({gl}) => gl.domElement.addEventListener('webglcontextlost', props.onLost, {once: true})}>
      <ambientLight intensity={.59}/>
      <directionalLight position={[3,5,5]} color="#ffe3cc" intensity={3.35}/>
      <directionalLight position={[-4,1,-3]} color="#8ebabb" intensity={2.7}/>
      <directionalLight position={[0,-2,3]} color="#ad4443" intensity={.72}/>
      <Camera {...props} focus={focus} metrics={metrics}/>
      <Human {...props} animate={animate} onReady={setNodes} anchor={anchor} outflowAnchor={outflowAnchor} metrics={metrics}/>
      {chapter === 'vessel' && <Vessel {...props} animate={animate} pressure={label.pressure}/>}
      <Sample metrics={metrics} host={host} animate={animate}/>
    </Canvas>
    {active && chapter !== 'vessel' && <div className="anchor" ref={anchor} aria-hidden="true">{label.name}</div>}
    {chapter === 'heart' && <div className="anchor outflow-anchor" ref={outflowAnchor} aria-hidden="true">{label.outflow}</div>}
  </div>;
}
