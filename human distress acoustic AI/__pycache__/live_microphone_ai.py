import numpy as np
import sounddevice as sd
from scipy.signal import spectrogram
import plotly.graph_objs as go
import dash
from dash import dcc, html
from dash.dependencies import Input, Output

# ===== SETTINGS =====
SAMPLE_RATE = 22050
DURATION = 3  # seconds

# ===== RECORD FUNCTION =====
def record_audio():
    print("Listening...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    audio = audio.flatten()
    return audio

# ===== FEATURE FUNCTION =====
def extract_features(data):
    data = data / np.max(np.abs(data))
    energy = np.sum(data**2)
    zcr = np.mean(np.abs(np.diff(np.sign(data))))
    return energy, zcr

# ===== DASH APP =====
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("LIVE COUGH DETECTION SYSTEM"),

    html.Button("Record Sound", id="record-btn", n_clicks=0),

    html.Div(id="output-text"),

    dcc.Graph(id="live-graph")
])

# ===== CALLBACK =====
@app.callback(
    [Output("live-graph", "figure"),
     Output("output-text", "children")],
    [Input("record-btn", "n_clicks")]
)
def update_live(n):

    if n == 0:
        return go.Figure(), "Click button to start recording"

    data = record_audio()

    # TIME AXIS
    time = np.linspace(0, len(data)/SAMPLE_RATE, num=len(data))

    # FEATURES
    energy, zcr = extract_features(data)

    # SIMPLE DETECTION LOGIC
    if energy > 0.05 and zcr > 0.1:
        result = "⚠️ Possible Distress (Strong Cough)"
    elif energy > 0.02:
        result = "⚠️ Mild Cough"
    else:
        result = "✅ Normal Sound"

    # GRAPH
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time, y=data, mode='lines'))
    fig.update_layout(title="Live Waveform")

    return fig, f"Detected: {result} | Energy: {energy:.4f} | ZCR: {zcr:.4f}"

# ===== RUN =====
if __name__ == "__main__":
    app.run(debug=True)