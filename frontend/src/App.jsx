import { useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import {
  Shape,
  Color,
  ExtrudeGeometry,
  Float32BufferAttribute,
} from "three";

// Convert temperature into a blue-to-red colour gradient
function getTemperatureColor(temperature, minimum, maximum) {
  const range = maximum - minimum;
  const value = range === 0 ? 0 : (temperature - minimum) / range;
  const t = Math.max(0, Math.min(1, value));

  const stops = [
    { position: 0, color: new Color("#0000ff") },
    { position: 0.25, color: new Color("#00ffff") },
    { position: 0.5, color: new Color("#00ff00") },
    { position: 0.75, color: new Color("#ffff00") },
    { position: 1, color: new Color("#ff0000") },
  ];

  for (let i = 0; i < stops.length - 1; i++) {
    const first = stops[i];
    const second = stops[i + 1];

    if (t <= second.position) {
      const localT =
        (t - first.position) /
        (second.position - first.position);

      return new Color().lerpColors(
        first.color,
        second.color,
        localT
      );
    }
  }

  return new Color("#ff0000");
}

function TurbineBlade({ temperatureData, temperatureStats, onTemperatureSelect }) {
  const bladeShape = useMemo(() => {
    const shape = new Shape();

    shape.moveTo(-0.48, -1.1);

    shape.bezierCurveTo(
      -0.62, -0.35,
      -0.38, 0.65,
      0.18, 1.15
    );

    shape.bezierCurveTo(
      0.65, 0.75,
      0.52, -0.35,
      0.48, -1.1
    );

    shape.closePath();
    return shape;
  }, []);

  // Create the original blade geometry and apply PINN vertex colours
  const bladeGeometry = useMemo(() => {
    const geometry = new ExtrudeGeometry(bladeShape, {
      depth: 0.18,
      bevelEnabled: true,
      bevelThickness: 0.05,
      bevelSize: 0.05,
      bevelSegments: 4,
      curveSegments: 24,
    });

    if (
      temperatureData.length === 0 ||
      !temperatureStats
    ) {
      return geometry;
    }

    geometry.computeBoundingBox();

    const bounds = geometry.boundingBox;

    // Find the unique coordinate values in the PINN grid
    const xValues = [...new Set(temperatureData.map(p => p.x))].sort((a, b) => a - b);
    const yValues = [...new Set(temperatureData.map(p => p.y))].sort((a, b) => a - b);
    const zValues = [...new Set(temperatureData.map(p => p.z))].sort((a, b) => a - b);

// Store PINN temperatures in a structured 3D grid
const temperatureMap = new Map();

temperatureData.forEach((point) => {
  const ix = Math.round(
    ((point.x - xValues[0]) /
      (xValues[xValues.length - 1] - xValues[0])) *
      (xValues.length - 1)
  );

  const iy = Math.round(
    ((point.y - yValues[0]) /
      (yValues[yValues.length - 1] - yValues[0])) *
      (yValues.length - 1)
  );

  const iz = Math.round(
    ((point.z - zValues[0]) /
      (zValues[zValues.length - 1] - zValues[0])) *
      (zValues.length - 1)
  );

  temperatureMap.set(`${ix},${iy},${iz}`, point.temperature);
});

// Trilinear interpolation of the temperature field
function interpolateTemperature(nx, ny, nz) {
  const gx = Math.max(0, Math.min(1, nx)) * (xValues.length - 1);
  const gy = Math.max(0, Math.min(1, ny)) * (yValues.length - 1);
  const gz = Math.max(0, Math.min(1, nz)) * (zValues.length - 1);

  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const z0 = Math.floor(gz);

  const x1 = Math.min(x0 + 1, xValues.length - 1);
  const y1 = Math.min(y0 + 1, yValues.length - 1);
  const z1 = Math.min(z0 + 1, zValues.length - 1);

  const dx = gx - x0;
  const dy = gy - y0;
  const dz = gz - z0;

  function getTemp(x, y, z) {
    return temperatureMap.get(`${x},${y},${z}`);
  }

  const c000 = getTemp(x0, y0, z0);
  const c100 = getTemp(x1, y0, z0);
  const c010 = getTemp(x0, y1, z0);
  const c110 = getTemp(x1, y1, z0);

  const c001 = getTemp(x0, y0, z1);
  const c101 = getTemp(x1, y0, z1);
  const c011 = getTemp(x0, y1, z1);
  const c111 = getTemp(x1, y1, z1);

  const c00 = c000 * (1 - dx) + c100 * dx;
  const c10 = c010 * (1 - dx) + c110 * dx;
  const c01 = c001 * (1 - dx) + c101 * dx;
  const c11 = c011 * (1 - dx) + c111 * dx;

  const c0 = c00 * (1 - dy) + c10 * dy;
  const c1 = c01 * (1 - dy) + c11 * dy;

  return c0 * (1 - dz) + c1 * dz;
}

// Apply interpolated temperature colours to every blade vertex
const positions = geometry.attributes.position;
const colors = [];

for (let i = 0; i < positions.count; i++) {
  const x = positions.getX(i);
  const y = positions.getY(i);
  const z = positions.getZ(i);

  const nx =
    (x - bounds.min.x) /
    (bounds.max.x - bounds.min.x);

  const ny =
    (y - bounds.min.y) /
    (bounds.max.y - bounds.min.y);

  const nz =
    (z - bounds.min.z) /
    (bounds.max.z - bounds.min.z);

  const temperature = interpolateTemperature(nx, ny, nz);

  const color = getTemperatureColor(
    temperature,
    temperatureStats.minimum,
    temperatureStats.maximum
  );

  colors.push(color.r, color.g, color.b);
}

    geometry.setAttribute(
      "color",
      new Float32BufferAttribute(colors, 3)
    );

    geometry.computeVertexNormals();

    return geometry;
  }, [bladeShape, temperatureData, temperatureStats]);

  return (
    <group>
      {/* Main turbine blade */}
      <mesh
  geometry={bladeGeometry}
  rotation={[0, 0, -0.12]}
  onClick={(event) => {
    event.stopPropagation();

    const localPoint = event.object.worldToLocal(
      event.point.clone()
    );

    const bounds = bladeGeometry.boundingBox;

    const nx =
      (localPoint.x - bounds.min.x) /
      (bounds.max.x - bounds.min.x);

    const ny =
      (localPoint.y - bounds.min.y) /
      (bounds.max.y - bounds.min.y);

    const nz =
      (localPoint.z - bounds.min.z) /
      (bounds.max.z - bounds.min.z);

    // Find the nearest PINN grid point
    let nearestPoint = null;
    let minimumDistance = Infinity;

    temperatureData.forEach((point) => {
      const distance =
        Math.pow(point.x - nx, 2) +
        Math.pow(point.y - ny, 2) +
        Math.pow(point.z - nz, 2);

      if (distance < minimumDistance) {
        minimumDistance = distance;
        nearestPoint = point;
      }
    });

    if (nearestPoint) {
      onTemperatureSelect(nearestPoint.temperature);
    }
  }}
>
        <meshStandardMaterial
          vertexColors
          metalness={0.65}
          roughness={0.3}
        />
      </mesh>

      {/* Original blade mounting hub */}
      <mesh
        position={[0, -1.2, 0.05]}
        rotation={[Math.PI / 2, 0, 0]}
      >
        <cylinderGeometry args={[0.3, 0.3, 0.25, 32]} />

        <meshStandardMaterial
          color="#52677d"
          metalness={0.8}
          roughness={0.3}
        />
      </mesh>
    </group>
  );
}

function App() {
  const [temperatureData, setTemperatureData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedTemperature, setSelectedTemperature] = useState(null);

  // Load PINN temperature data
  useEffect(() => {
    async function loadTemperatureData() {
      try {
        const response = await fetch(
          "/data/pinn_temperature_grid.csv"
        );

        if (!response.ok) {
          throw new Error(
            `Failed to load CSV: HTTP ${response.status}`
          );
        }

        const csvText = await response.text();
        const rows = csvText.trim().split(/\r?\n/);

        const parsedData = rows.slice(1).map((row) => {
          const values = row.split(",").map(Number);

          return {
            x: values[0],
            y: values[1],
            z: values[2],
            t: values[3],
            temperature: values[4],
          };
        });

        if (
          parsedData.length === 0 ||
          parsedData.some((point) =>
            Object.values(point).some(
              (value) => !Number.isFinite(value)
            )
          )
        ) {
          throw new Error("Invalid or empty temperature data.");
        }

        setTemperatureData(parsedData);
        setError("");
      } catch (err) {
        console.error("Temperature loading error:", err);
        setError(err.message);
      } finally {
        setLoading(false);
      }
    }

    loadTemperatureData();
  }, []);

  // Calculate temperature range
  const temperatureStats = useMemo(() => {
    if (temperatureData.length === 0) {
      return null;
    }

    const temperatures = temperatureData.map(
      (point) => point.temperature
    );

    return {
      minimum: Math.min(...temperatures),
      maximum: Math.max(...temperatures),
    };
  }, [temperatureData]);

  return (
    <div
      style={{
        width: "100vw",
        height: "100vh",
        background: "#101820",
        position: "relative",
      }}
    >
      <div
        style={{
          position: "absolute",
          top: 10,
          left: 0,
          width: "100%",
          zIndex: 10,
          textAlign: "center",
          color: "white",
          pointerEvents: "none",
        }}
      >
        <h2>AeroTwin - PINN Turbine Visualization</h2>

        {loading && "Loading PINN temperature data..."}

        {!loading && !error && temperatureStats && (
          <>
            <div>PINN Temperature Data Loaded Successfully</div>
            <div>Data points: {temperatureData.length}</div>
            <div>
              Temperature range:{" "}
              {temperatureStats.minimum.toFixed(2)} K -{" "}
              {temperatureStats.maximum.toFixed(2)} K
            </div>
            <div
  style={{
    marginTop: "12px",
    padding: "10px",
    background: "#263746",
    borderRadius: "8px",
    display: "inline-block",
    fontSize: "14px",
  }}
>
  {selectedTemperature === null
    ? "Click on the blade to inspect temperature"
    : `Selected Temperature: ${selectedTemperature.toFixed(2)} K`}
</div>

            <div
  style={{
    width: "260px",
    margin: "12px auto",
    textAlign: "center",
    fontSize: "13px",
  }}
>
  <div
    style={{
      height: "14px",
      borderRadius: "5px",
      background:
        "linear-gradient(to right, blue, cyan, lime, yellow, red)",
    }}
  />

  <div
    style={{
      display: "flex",
      justifyContent: "space-between",
      marginTop: "5px",
    }}
  >
    <span>{temperatureStats.minimum.toFixed(1)} K</span>
    <span>{temperatureStats.maximum.toFixed(1)} K</span>
  </div>

  <div style={{ marginTop: "4px" }}>
    PINN Temperature Distribution
  </div>
</div>
          </>
        )}

        {error && <div style={{ color: "red" }}>{error}</div>}
      </div>

      <Canvas camera={{ position: [3, 2, 5], fov: 45 }}>
        <ambientLight intensity={1.5} />
        <directionalLight position={[5, 5, 5]} intensity={2} />

        <TurbineBlade
  temperatureData={temperatureData}
  temperatureStats={temperatureStats}
  onTemperatureSelect={setSelectedTemperature}
/>

        <OrbitControls enableDamping />
        <gridHelper args={[6, 12, "#456", "#263746"]} />
      </Canvas>
    </div>
  );
}

export default App;