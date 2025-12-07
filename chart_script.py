import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# Define the system architecture components with positions and categories
nodes = [
    # Data Sources Layer (top)
    {"id": "dhan_ws", "label": "Dhan WebSocket", "category": "data_source", "x": 1, "y": 6, "short": "Dhan WS"},
    {"id": "vix_api", "label": "VIX API", "category": "data_source", "x": 3, "y": 6, "short": "VIX API"},
    {"id": "market_depth", "label": "Market Depth", "category": "data_source", "x": 5, "y": 6, "short": "Market Depth"},
    
    # Data Processing Layer
    {"id": "token_mgmt", "label": "Token Manager", "category": "processing", "x": 0.5, "y": 5, "short": "Token Mgmt"},
    {"id": "preprocessing", "label": "Data Preprocessing", "category": "processing", "x": 2.5, "y": 5, "short": "Preprocessing"},
    {"id": "feature_eng", "label": "Feature Engineering", "category": "processing", "x": 4.5, "y": 5, "short": "Feature Eng"},
    
    # Machine Learning Layer
    {"id": "lstm", "label": "Enhanced LSTM", "category": "ml", "x": 1, "y": 4, "short": "LSTM"},
    {"id": "transformer", "label": "Transformer", "category": "ml", "x": 3, "y": 4, "short": "Transformer"},
    {"id": "hybrid", "label": "Hybrid Model", "category": "ml", "x": 5, "y": 4, "short": "Hybrid"},
    {"id": "online_learning", "label": "Online Learning", "category": "ml", "x": 3, "y": 3.5, "short": "Online Learn"},
    
    # Storage & Backup Layer
    {"id": "local_csv", "label": "Local CSV", "category": "storage", "x": 1, "y": 3, "short": "Local CSV"},
    {"id": "google_drive", "label": "Google Drive", "category": "storage", "x": 3, "y": 3, "short": "Google Drive"},
    {"id": "model_storage", "label": "Model Storage", "category": "storage", "x": 5, "y": 3, "short": "Model Store"},
    
    # MLOps & Monitoring Layer
    {"id": "mlflow", "label": "MLflow", "category": "mlops", "x": 1, "y": 2, "short": "MLflow"},
    {"id": "wandb", "label": "Weights & Biases", "category": "mlops", "x": 3, "y": 2, "short": "W&B"},
    {"id": "prometheus", "label": "Prometheus", "category": "mlops", "x": 5, "y": 2, "short": "Prometheus"},
    
    # Deployment Layer (bottom)
    {"id": "docker", "label": "Docker Container", "category": "deployment", "x": 2, "y": 1, "short": "Docker"},
    {"id": "cloud_run", "label": "Cloud Run", "category": "deployment", "x": 4, "y": 1, "short": "Cloud Run"}
]

# Define connections between nodes
edges = [
    ("dhan_ws", "preprocessing"), ("vix_api", "preprocessing"), ("market_depth", "preprocessing"),
    ("token_mgmt", "dhan_ws"), ("token_mgmt", "vix_api"),
    ("preprocessing", "feature_eng"),
    ("feature_eng", "lstm"), ("feature_eng", "transformer"), ("feature_eng", "hybrid"),
    ("lstm", "online_learning"), ("transformer", "online_learning"), ("hybrid", "online_learning"),
    ("online_learning", "local_csv"), ("online_learning", "google_drive"), ("online_learning", "model_storage"),
    ("local_csv", "mlflow"), ("google_drive", "wandb"), ("model_storage", "prometheus"),
    ("mlflow", "docker"), ("wandb", "docker"), ("prometheus", "docker"),
    ("docker", "cloud_run")
]

# Create node lookup for easy access
node_dict = {node["id"]: node for node in nodes}

# Define colors for each category
colors = {
    "data_source": "#1FB8CD",    # Strong cyan
    "processing": "#DB4545",     # Bright red  
    "ml": "#2E8B57",            # Sea green
    "storage": "#5D878F",       # Cyan
    "mlops": "#D2BA4C",         # Moderate yellow
    "deployment": "#B4413C"      # Moderate red
}

# Create the figure
fig = go.Figure()

# Add edges (arrows) first so they appear behind nodes
for start_id, end_id in edges:
    start_node = node_dict[start_id]
    end_node = node_dict[end_id]
    
    # Add arrow line
    fig.add_trace(go.Scatter(
        x=[start_node["x"], end_node["x"]],
        y=[start_node["y"], end_node["y"]],
        mode='lines',
        line=dict(color='#333333', width=2),
        showlegend=False,
        hoverinfo='skip'
    ))
    
    # Add arrowhead
    dx = end_node["x"] - start_node["x"]
    dy = end_node["y"] - start_node["y"]
    length = np.sqrt(dx**2 + dy**2)
    if length > 0:
        # Normalize and scale for arrowhead
        dx_norm = dx / length * 0.1
        dy_norm = dy / length * 0.1
        
        # Arrowhead position (slightly before the end node)
        arrow_x = end_node["x"] - dx_norm
        arrow_y = end_node["y"] - dy_norm
        
        fig.add_annotation(
            x=arrow_x, y=arrow_y,
            ax=start_node["x"], ay=start_node["y"],
            xref='x', yref='y',
            axref='x', ayref='y',
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor='#333333',
            showarrow=True,
            text='',
        )

# Add nodes grouped by category for legend
categories_added = set()
for node in nodes:
    color = colors[node["category"]]
    
    # Determine if this is the first node of this category (for legend)
    show_legend = node["category"] not in categories_added
    if show_legend:
        categories_added.add(node["category"])
    
    # Map category to readable name
    legend_names = {
        "data_source": "Data Sources",
        "processing": "Data Processing", 
        "ml": "Machine Learning",
        "storage": "Storage & Backup",
        "mlops": "MLOps & Monitor",
        "deployment": "Deployment"
    }
    
    fig.add_trace(go.Scatter(
        x=[node["x"]],
        y=[node["y"]],
        mode='markers+text',
        marker=dict(
            size=40,
            color=color,
            line=dict(color='white', width=2)
        ),
        text=[node["short"]],
        textposition="middle center",
        textfont=dict(color='white', size=10, family='Arial Black'),
        name=legend_names[node["category"]],
        showlegend=show_legend,
        hovertemplate=f'<b>{node["label"]}</b><br>Layer: {legend_names[node["category"]]}<extra></extra>'
    ))

# Update layout
fig.update_layout(
    title="Enhanced Dhan Trading System",
    xaxis=dict(
        showgrid=False,
        showticklabels=False,
        zeroline=False,
        range=[-0.5, 6]
    ),
    yaxis=dict(
        showgrid=False, 
        showticklabels=False,
        zeroline=False,
        range=[0.5, 6.5]
    ),
    plot_bgcolor='white',
    paper_bgcolor='white',
    legend=dict(
        orientation='h',
        yanchor='bottom',
        y=1.05,
        xanchor='center', 
        x=0.5
    )
)

# Save the chart
fig.write_image("enhanced_dhan_system_architecture.png")
fig.write_image("enhanced_dhan_system_architecture.svg", format="svg")

print("Enhanced Dhan Trading System architecture diagram created successfully!")
print("Files saved: enhanced_dhan_system_architecture.png and enhanced_dhan_system_architecture.svg")