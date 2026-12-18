
import { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { Shape } from "three";

function TurbineBlade() {
  const bladeShape = useMemo(() => {
    const shape = new Shape();

    shape.moveTo(-0.28, -1.1);
    shape.bezierCurveTo(-0.34, -0.3, -0.18, 0.65, 0.12, 1.15);
    shape.bezierCurveTo(0.38, 0.8, 0.3, -0.2, 0.28, -1.1);
    shape.closePath();

    return shape;
  }, []);

  return (
    <group>
      {/* Turbine blade */}
      <mesh rotation={[0, 0, -0.12]}>
        <extrudeGeometry
          args={[
            bladeShape,
            {
              depth: 0.14,
              bevelEnabled: true,
              bevelThickness: 0.04,
              bevelSize: 0.04,
              bevelSegments: 3,
            },
          ]}
        />
        <meshStandardMaterial
          color="#91b7d5"
          metalness={0.8}
          roughness={0.25}
        />
      </mesh>

      {/* Blade mounting hub */}
      <mesh position={[0, -1.2, 0.05]}>
        <cylinderGeometry args={[0.3, 0.3, 0.25, 32]} />
        <meshStandardMaterial color="#52677d" metalness={0.8} />
      </mesh>
    </group>
  );
}

function App() {
  return (
    <div style={{ width: "100vw", height: "100vh", background: "#101820" }}>
      <h2 style={{ color: "white", textAlign: "center", padding: "16px" }}>
        AeroTwin - Turbine Blade Visualization
      </h2>

      <Canvas camera={{ position: [3, 2, 5], fov: 45 }}>
        <ambientLight intensity={1.5} />
        <directionalLight position={[5, 5, 5]} intensity={2} />

        <TurbineBlade />

        <OrbitControls enableDamping />
        <gridHelper args={[6, 12, "#456", "#263746"]} />
      </Canvas>
    </div>
  );
}

export default App;