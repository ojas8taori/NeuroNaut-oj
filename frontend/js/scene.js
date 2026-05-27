import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export function initScene(container) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b1224);
  scene.fog = new THREE.Fog(0x0b1224, 18, 140);

  const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 400);
  camera.position.set(12, 14, 24);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(container.clientWidth, container.clientHeight);
  container.appendChild(renderer.domElement);
  renderer.domElement.addEventListener("contextmenu", (event) => {
    event.preventDefault();
  });

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 4;
  controls.maxDistance = 200;
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.panSpeed = 0.8;
  controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.DOLLY,
    RIGHT: THREE.MOUSE.PAN,
  };

  scene.add(new THREE.AmbientLight(0x8aa4ff, 0.45));

  const keyLight = new THREE.DirectionalLight(0xffffff, 0.8);
  keyLight.position.set(10, 20, 10);
  scene.add(keyLight);

  const rimLight = new THREE.PointLight(0x2dd4bf, 1.2, 120);
  rimLight.position.set(-12, 8, -10);
  scene.add(rimLight);

  const stars = createStarfield();
  scene.add(stars);

  let tick = null;
  let last = 0;

  function renderLoop(time) {
    const delta = (time - last) / 1000;
    last = time;
    if (tick) {
      tick(delta);
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(renderLoop);
  }

  function resize() {
    const { width, height } = container.getBoundingClientRect();
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
  }

  window.addEventListener("resize", resize);
  resize();
  requestAnimationFrame(renderLoop);

  return {
    scene,
    camera,
    renderer,
    controls,
    setTick(nextTick) {
      tick = nextTick;
    },
  };
}

function createStarfield() {
  const geometry = new THREE.BufferGeometry();
  const starCount = 160;
  const positions = new Float32Array(starCount * 3);

  for (let i = 0; i < starCount; i += 1) {
    const radius = 120 * Math.random();
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    positions[i * 3] = radius * Math.sin(phi) * Math.cos(theta);
    positions[i * 3 + 1] = radius * Math.cos(phi);
    positions[i * 3 + 2] = radius * Math.sin(phi) * Math.sin(theta);
  }

  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const material = new THREE.PointsMaterial({
    color: 0x1f2b44,
    size: 0.7,
    transparent: true,
    opacity: 0.4,
  });
  return new THREE.Points(geometry, material);
}
