import { COLORS } from "./colors";

export function Card({ children, title, style }) {
  return (
    <div
      style={{
        background: COLORS.surface,
        border: `1px solid ${COLORS.border}`,
        borderRadius: 12,
        padding: 24,
        marginBottom: 20,
        ...style,
      }}
    >
      {title && (
        <h3
          style={{
            margin: "0 0 16px 0",
            color: COLORS.accent,
            fontSize: 18,
            fontWeight: 600,
            letterSpacing: "0.02em",
          }}
        >
          {title}
        </h3>
      )}
      {children}
    </div>
  );
}

export function Button({ children, onClick, active, color, style, disabled }) {
  const c = color || COLORS.accent;
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      style={{
        padding: "8px 18px",
        borderRadius: 8,
        border: active ? `2px solid ${c}` : `1px solid ${COLORS.border}`,
        background: active ? `${c}22` : "transparent",
        color: active ? c : COLORS.textDim,
        cursor: disabled ? "not-allowed" : "pointer",
        fontSize: 13,
        fontWeight: 500,
        transition: "all 0.2s",
        opacity: disabled ? 0.5 : 1,
        fontFamily: "inherit",
        ...style,
      }}
    >
      {children}
    </button>
  );
}

export function Slider({ label, value, onChange, min = 0, max = 1, step = 0.01 }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          marginBottom: 4,
        }}
      >
        <span style={{ color: COLORS.textDim, fontSize: 13 }}>{label}</span>
        <span style={{ color: COLORS.accent, fontSize: 13, fontWeight: 600 }}>
          {typeof value === "number" ? value.toFixed(step < 1 ? 2 : 0) : value}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ width: "100%", accentColor: COLORS.accent }}
      />
    </div>
  );
}

export function Badge({ text, color }) {
  return (
    <span
      style={{
        background: `${color || COLORS.accent}22`,
        color: color || COLORS.accent,
        padding: "3px 10px",
        borderRadius: 20,
        fontSize: 11,
        fontWeight: 600,
        letterSpacing: "0.05em",
      }}
    >
      {text}
    </span>
  );
}

export function InfoBox({ children, type = "info" }) {
  const colors = {
    info: COLORS.accentBlue,
    success: COLORS.accent,
    warning: COLORS.accentOrange,
  };
  return (
    <div
      style={{
        background: `${colors[type]}11`,
        border: `1px solid ${colors[type]}33`,
        borderRadius: 8,
        padding: "12px 16px",
        marginBottom: 12,
        color: COLORS.text,
        fontSize: 13,
        lineHeight: 1.6,
      }}
    >
      {children}
    </div>
  );
}
