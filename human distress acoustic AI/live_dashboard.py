import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

import dash
from dash import dcc, html
from dash.dependencies import Input, Output

import plotly.graph_objs as go

# ===== LOAD DATA =====
folder_path = "sounds/cough"

file_data = {}

for file in os.listdir(folder_path):
    if file.endswith(".wav"):
        path = os.path.join(folder_path, file)

        sr, data = wavfile.read(path)

        if len(data.shape) > 1:
            data = data.mean(axis=1)

        data = data / np.max(np.abs(data))

        time = np.linspace(0, len(data)/sr, num=len(data))

        energy = np.sum(data**2)
        zcr = np.mean(np.abs(np.diff(np.sign(data))))

        f, t, Sxx = spectrogram(data, fs=sr)

        file_data[file] = {
            "data": data,
            "time": time,
            "energy": energy,
            "zcr": zcr,
            "spectrogram": (f, t, Sxx)
        }

# ===== DASH APP =====
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Cough Sound Live Analysis"),

    dcc.Dropdown(
        id='file-dropdown',
        options=[{'label': f, 'value': f} for f in file_data.keys()],
        value=list(file_data.keys())[0]
    ),

    dcc.Dropdown(
        id='graph-type',
        options=[
            {'label': 'Waveform', 'value': 'wave'},
            {'label': 'Spectrogram', 'value': 'spec'},
            {'label': 'Energy Bar', 'value': 'bar'},
            {'label': 'ZCR Line', 'value': 'line'},
        ],
        value='wave'
    ),

    dcc.Graph(id='graph-output')
])

# ===== UPDATE GRAPH =====
@app.callback(
    Output('graph-output', 'figure'),
    [Input('file-dropdown', 'value'),
     Input('graph-type', 'value')]
)
def update_graph(selected_file, graph_type):

    data = file_data[selected_file]

    if graph_type == 'wave':
        return go.Figure(
            data=[go.Scatter(x=data["time"], y=data["data"])],
            layout=go.Layout(title="Waveform")
        )

    elif graph_type == 'spec':
        f, t, Sxx = data["spectrogram"]
        return go.Figure(
            data=[go.Heatmap(z=10*np.log10(Sxx), x=t, y=f)],
            layout=go.Layout(title="Spectrogram")
        )

    elif graph_type == 'bar':
        return go.Figure(
            data=[go.Bar(x=[selected_file], y=[data["energy"]])],
            layout=go.Layout(title="Energy")
        )

    elif graph_type == 'line':
        return go.Figure(
            data=[go.Scatter(x=[selected_file], y=[data["zcr"]], mode='lines+markers')],
            layout=go.Layout(title="ZCR")
        )

# ===== RUN APP =====
if __name__ == '__main__':
    app.run(debug=True)
