import pandas as pd
import numpy as np
from dash import Dash, dcc, html
import plotly.graph_objects as go
from scipy.signal import correlate

# =========================
# LOAD CSV
# =========================
df = pd.read_csv(r"C:\Users\redde\Downloads\fivepulse.csv")
df.columns = df.columns.str.strip()

def get_pair(t, v):
    d = df[[t, v]].dropna()
    return d[t].values, d[v].values

t1, v1 = get_pair("Time_1", "Voltage_1")
t2, v2 = get_pair("Time_2", "Voltage_2")
t3, v3 = get_pair("Time_3", "Voltage_3")
t4, v4 = get_pair("Time_4", "Voltage_4")

# =========================
# ALIGN FUNCTION (TIME + OFFSET)
# =========================
def align_signal(t_ref, v_ref, t_target, v_target):

    # Normalize time
    t_ref = t_ref - t_ref.min()
    t_target = t_target - t_target.min()

    # Interpolate to common grid
    t_max = min(t_ref.max(), t_target.max())
    common_t = np.linspace(0, t_max, 1000)

    v_ref_i = np.interp(common_t, t_ref, v_ref)
    v_target_i = np.interp(common_t, t_target, v_target)

    # -------- TIME ALIGN --------
    corr = correlate(v_target_i - np.mean(v_target_i),
                     v_ref_i - np.mean(v_ref_i),
                     mode='full')

    shift_idx = corr.argmax() - len(v_ref_i)
    dt = common_t[1] - common_t[0]
    time_shift = shift_idx * dt

    t_target_aligned = t_target - time_shift

    # -------- VOLTAGE OFFSET REMOVE --------
    v_target_interp = np.interp(common_t, t_target_aligned, v_target)

    offset = np.mean(v_ref_i - v_target_interp)

    v_target_corrected = v_target + offset

    return t_ref, v_ref, t_target_aligned, v_target_corrected

# =========================
# APPLY ALIGNMENT
# =========================
t1, v1, t2_a, v2_a = align_signal(t1, v1, t2, v2)
t3, v3, t4_a, v4_a = align_signal(t3, v3, t4, v4)

# =========================
# PLOT
# =========================
fig = go.Figure()

# Cell 1
fig.add_trace(go.Scatter(x=t1, y=v1, name="C1-Set1-3ah", line=dict(color="blue")))
fig.add_trace(go.Scatter(x=t2_a, y=v2_a, name="C1-Set2-3ah (Aligned)", line=dict(color="cyan", dash="solid")))

# Cell 2
fig.add_trace(go.Scatter(x=t3, y=v3, name="C2-Set1-4ah", line=dict(color="red"), yaxis="y2"))
fig.add_trace(go.Scatter(x=t4_a, y=v4_a, name="C2-Set2-4ah (Aligned)", line=dict(color="orange", dash="solid"), yaxis="y2"))

# =========================
# LAYOUT
# =========================
fig.update_layout(
    template="plotly_white",
    height=650,
    hovermode="x unified",

    xaxis=dict(title=dict(text="Time (s)"), gridcolor="lightgray"),

    yaxis=dict(
        title=dict(text="Cell 1 Voltage (V)", font=dict(color="blue")),
        tickfont=dict(color="blue")
    ),

    yaxis2=dict(
        title=dict(text="Cell 2 Voltage (V)", font=dict(color="red")),
        tickfont=dict(color="red"),
        overlaying="y",
        side="right"
    )
)

# =========================
# DASH APP
# =========================
app = Dash(__name__)
app.layout = html.Div([
    html.H3("Fully Aligned Voltage Comparison", style={"textAlign": "center"}),
    dcc.Graph(figure=fig)
])

if __name__ == "__main__":
    app.run(debug=True)