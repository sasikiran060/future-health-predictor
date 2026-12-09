import React, {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {Canvas, useFrame, useLoader, useThree} from '@react-three/fiber';
import {Box3, Vector3} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import {organs} from './organs';

const vector = new Vector3();
const modelUrl = new URL('./models/anatomy.glb', document.baseURI).href;
const overview = new Vector3(0, 0, 0);

function Camera({active, isolated, targets, reduced, command, onCamera}) {
  const {camera, gl, invalidate} = useThree();
  const controls = useRef(null);
  const animation = useRef(null);

  useEffect(() => {
    const orbit = new OrbitControls(camera, gl.domElement);
    orbit.enablePan = false;
    orbit.minDistance = .16;
    orbit.maxDistance = 5;
    orbit.enableDamping = !reduced;
    orbit.dampingFactor = .16;
    const update = () => {
      onCamera(camera.position.toArray().map(v => v.toFixed(3)).join(','));
      invalidate();
    };
    const interrupt = () => { animation.current = null; };
    orbit.addEventListener('change', update);
    orbit.addEventListener('start', interrupt);
    controls.current = orbit;
    orbit.update();
    update();
    return () => { orbit.dispose(); controls.current = null; };
  }, [camera, gl, invalidate, reduced, onCamera]);

  useEffect(() => {
    if (!controls.current) return;
    const target = isolated && targets[active] ? targets[active].center : overview;
    const distance = isolated && targets[active] ? Math.max(.22, targets[active].size * 2.5) : 2.65;
    animation.current = {target, position: vector.set(.12, .05, 1).normalize().multiplyScalar(distance).add(target).clone()};
    invalidate();
  }, [active, isolated, targets, invalidate]);

  useEffect(() => {
    const orbit = controls.current;
    if (!orbit || !command) return;
    animation.current = null;
    if (command.action === 'reset') {
      orbit.target.copy(overview);
      camera.position.set(.3, .12, 2.63);
    } else {
      const factor = command.action === 'in' ? .8 : 1.25;
      const offset = camera.position.clone().sub(orbit.target);
      if (command.action === 'left' || command.action === 'right') {
        offset.applyAxisAngle(new Vector3(0, 1, 0), command.action === 'left' ? -.3 : .3);
      } else offset.setLength(Math.max(orbit.minDistance, Math.min(orbit.maxDistance, offset.length() * factor)));
      camera.position.copy(orbit.target).add(offset);
    }
    orbit.update();
    invalidate();
  }, [command, camera, invalidate]);

  useFrame((_, delta) => {
    const orbit = controls.current;
    if (!orbit) return;
    if (animation.current) {
      const {target, position} = animation.current;
      const fraction = reduced ? 1 : 1 - Math.exp(-9 * delta);
      orbit.target.lerp(target, fraction);
      camera.position.lerp(position, fraction);
      if (camera.position.distanceTo(position) < .002 && orbit.target.distanceTo(target) < .002) {
        orbit.target.copy(target);
        camera.position.copy(position);
        animation.current = null;
      } else invalidate();
    }
    orbit.update();
  });
  return null;
}

function Anatomy({active, isolated, hovered, onHover, onChoose, onTargets, rate, motion}) {
  const animated = useRef({});
  useFrame(({clock}) => {
    if (!motion) return;
    const elapsed = clock.getElapsedTime();
    for (const [key, period] of [['Heart', 60 / rate], ['Lungs', 4]]) {
      const mesh = animated.current[key];
      const center = assets.targets[key]?.center;
      if (!mesh || !center) continue;
      const pulse = (1 - Math.cos(elapsed * 2 * Math.PI / period)) / 2;
      const scale = 1 + (key === 'Heart' ? .065 : .035) * pulse;
      mesh.scale.setScalar(scale);
      mesh.position.copy(center).multiplyScalar(1 - scale);
    }
  });
  useEffect(() => {
    if (motion) return;
    Object.values(animated.current).forEach(mesh => {
      mesh?.scale.setScalar(1);
      mesh?.position.set(0, 0, 0);
    });
  }, [motion]);
  const {scene} = useLoader(GLTFLoader, modelUrl, loader => loader.setMeshoptDecoder(MeshoptDecoder));
  const assets = useMemo(() => {
    const nodes = [];
    const targets = {};
    scene.updateMatrixWorld(true);
    scene.traverse(mesh => {
      if (!mesh.isMesh) return;
      const key = mesh.name;
      const organ = organs[key];
      const geometry = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
      if (organ) {
        const box = new Box3().setFromBufferAttribute(geometry.attributes.position);
        targets[key] = {center: box.getCenter(new Vector3()), size: box.getSize(new Vector3()).length()};
      }
      nodes.push({key, geometry, organ});
    });
    return {nodes, targets};
  }, [scene]);
  useEffect(() => { onTargets(assets.targets); }, [assets, onTargets]);
  useEffect(() => () => assets.nodes.forEach(({geometry}) => geometry.dispose()), [assets]);

  return assets.nodes.map(({key, geometry, organ}) => (
    <mesh key={key} geometry={geometry}
      ref={key === 'Heart' || key === 'Lungs' ? node => { animated.current[key] = node; } : undefined}
      visible={!isolated || key === active} renderOrder={organ ? 0 : 1}
      onPointerOver={organ ? e => { e.stopPropagation(); onHover(key); } : undefined}
      onPointerOut={organ ? () => onHover(null) : undefined}
      onClick={organ ? e => { e.stopPropagation(); if (e.delta < 5) onChoose(key); } : undefined}>
      <meshStandardMaterial color={organ?.color ?? (key === 'Skin' ? '#6893ae' : '#c2b9a9')}
        roughness={.76} opacity={organ ? 1 : key === 'Skin' ? .105 : .32}
        transparent={!organ} depthWrite={!!organ}
        emissive={organ && (hovered === key || active === key) ? '#66d7e2' : '#000000'}
        emissiveIntensity={hovered === key ? .46 : .16}/>
    </mesh>
  ));
}

function Anchor({target, label}) {
  const point = useMemo(() => new Vector3(), []);
  useFrame(({camera}) => {
    if (!target || !label.current) return;
    point.copy(target.center).project(camera);
    label.current.style.left = `${(point.x + 1) * 50}%`;
    label.current.style.top = `${(1 - point.y) * 50}%`;
    label.current.style.visibility = Math.abs(point.x) <= 1 && Math.abs(point.y) <= 1 && point.z <= 1
      ? 'visible' : 'hidden';
  });
  return null;
}

export default function Body({active, isolated, hovered, onHover, onChoose, reduced, command,
  rate, animate, name}) {
  const [targets, setTargets] = useState({});
  const viewport = useRef(null);
  const label = useRef(null);
  const motion = animate && !reduced;
  const setCamera = useCallback(value => {
    if (viewport.current) viewport.current.dataset.camera = value;
  }, []);
  return <div className="viewport" ref={viewport} data-model-ready={Object.keys(targets).length === 6}
    aria-label="Interactive anatomical model">
    <Canvas dpr={[1, 1.45]} frameloop={motion ? 'always' : 'demand'} camera={{position:[.3,.12,2.63], fov:42, near:.02, far:14}}
      fallback={<div className="stage-message">WebGL is unavailable. Select an organ from the list.</div>}>
      <hemisphereLight args={['#bce2f4', '#896354', 2.05]}/>
      <directionalLight color="#fff5ec" position={[3,3,5]} intensity={2}/>
      <directionalLight color="#7cc4e4" position={[-3,1,-2]} intensity={1.2}/>
      <Camera {...{active, isolated, targets, reduced, command}} onCamera={setCamera}/>
      <Anchor target={targets[active]} label={label}/>
      <Anatomy {...{active, isolated, hovered, onHover, onChoose, rate, motion}} onTargets={setTargets}/>
    </Canvas>
    {targets[active] && <span className="organ-anchor" ref={label} aria-hidden="true">{name}</span>}
  </div>;
}
