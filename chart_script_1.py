import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# Create a feature engineering pipeline flowchart using plotly
fig = go.Figure()

# Define stage positions and colors from the data JSON
stages = [
    {"name": "Raw Data", "x": 1, "y": 2.5, "color": "#FF6B6B", 
     "features": ["OHLCV", "Mkt Depth (5)", "VIX Data", "Order Flow", "Vol Profile"]},
    {"name": "Tech Indicators", "x": 2.5, "y": 3.5, "color": "#4ECDC4",
     "features": ["SMA/EMA", "RSI (14)", "MACD", "Bollinger", "Support/Resist"]},
    {"name": "Microstructure", "x": 2.5, "y": 2.5, "color": "#45B7D1",
     "features": ["Bid-Ask Spread", "Flow Imbalance", "Weighted Mid", "VWAP", "Depth Slope"]},
    {"name": "VIX Features", "x": 2.5, "y": 1.5, "color": "#96CEB4",
     "features": ["VIX Regime", "VIX Momentum", "Fear Level", "VIX Volatility", "Transitions"]},
    {"name": "Normalization", "x": 4, "y": 2.5, "color": "#FFEAA7",
     "features": ["MinMax Scale", "Std Scale", "Feature Select", "Missing Handle"]},
    {"name": "ML Ready", "x": 5.5, "y": 2.5, "color": "#DDA0DD",
     "features": ["60+ Features", "Sequences", "Targets", "Train/Val"]}
]

# Add stage boxes with better spacing and alignment
for stage in stages:
    # Main stage box - larger for better readability
    fig.add_shape(
        type="rect",
        x0=stage["x"]-0.5, y0=stage["y"]-0.7,
        x1=stage["x"]+0.5, y1=stage["y"]+0.7,
        fillcolor=stage["color"],
        opacity=0.8,
        line=dict(color="black", width=2)
    )
    
    # Stage title with larger font
    fig.add_annotation(
        x=stage["x"], y=stage["y"]+0.4,
        text=f"<b>{stage['name']}</b>",
        showarrow=False,
        font=dict(size=14, color="black"),
        bgcolor="rgba(255,255,255,0.8)"
    )
    
    # Features list with better formatting and larger font
    features_text = "<br>".join(stage["features"])
    fig.add_annotation(
        x=stage["x"], y=stage["y"]-0.15,
        text=features_text,
        showarrow=False,
        font=dict(size=10, color="black"),
        bgcolor="rgba(255,255,255,0.7)"
    )

# Add clear arrows between stages showing the flow
arrows = [
    # From Raw Data to processing stages
    {"from": (1.5, 2.8), "to": (2.0, 3.5)},      # Raw -> Tech
    {"from": (1.5, 2.5), "to": (2.0, 2.5)},      # Raw -> Micro  
    {"from": (1.5, 2.2), "to": (2.0, 1.5)},      # Raw -> VIX
    # From processing stages to Normalization
    {"from": (3.0, 3.2), "to": (3.5, 2.8)},      # Tech -> Norm
    {"from": (3.0, 2.5), "to": (3.5, 2.5)},      # Micro -> Norm
    {"from": (3.0, 1.8), "to": (3.5, 2.2)},      # VIX -> Norm
    # From Normalization to ML Ready
    {"from": (4.5, 2.5), "to": (5.0, 2.5)}       # Norm -> ML
]

for arrow in arrows:
    fig.add_annotation(
        x=arrow["to"][0], y=arrow["to"][1],
        ax=arrow["from"][0], ay=arrow["from"][1],
        arrowhead=3,
        arrowsize=1.5,
        arrowwidth=3,
        arrowcolor="black"
    )

# Add pipeline flow labels
fig.add_annotation(
    x=3.25, y=4.2,
    text="Feature Engineering Pipeline",
    showarrow=False,
    font=dict(size=16, color="black"),
    bgcolor="rgba(255,255,255,0.9)"
)

# Update layout for better presentation
fig.update_layout(
    title="ML Feature Engineering Pipeline",
    showlegend=False,
    xaxis=dict(
        range=[0.3, 6.2],
        showgrid=False,
        showticklabels=False,
        zeroline=False
    ),
    yaxis=dict(
        range=[0.5, 4.5],
        showgrid=False,
        showticklabels=False,
        zeroline=False
    ),
    plot_bgcolor='white',
    paper_bgcolor='white'
)

# Save both PNG and SVG
fig.write_image("pipeline.png")
fig.write_image("pipeline.svg", format="svg")
print("Pipeline diagram saved as: pipeline.png and pipeline.svg")