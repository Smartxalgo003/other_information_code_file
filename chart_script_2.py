import plotly.graph_objects as go

# Data from the provided JSON
data = {
  "vix_levels": [
    {
      "regime": "Ultra Calm",
      "vix_range": "< 12",
      "market_mood": "Complacency",
      "behavior": "Low volatility, market at ease",
      "strategy": "Gradual profit-booking, tighten stop losses",
      "color": "#2ECC71",
      "level": 10
    },
    {
      "regime": "Stable",
      "vix_range": "12-16",
      "market_mood": "Optimism",
      "behavior": "Bull run, healthy consolidation",
      "strategy": "Accumulate quality stocks, maintain positions",
      "color": "#27AE60",
      "level": 14
    },
    {
      "regime": "Watchful",
      "vix_range": "16-20",
      "market_mood": "Caution",
      "behavior": "Ahead of events, mild concern",
      "strategy": "Hedge positions, consider protective puts",
      "color": "#F39C12",
      "level": 18
    },
    {
      "regime": "Nervous",
      "vix_range": "20-25",
      "market_mood": "Uncertainty",
      "behavior": "High volatility, conflicting signals",
      "strategy": "Trim positions, avoid naked shorts",
      "color": "#E67E22",
      "level": 22
    },
    {
      "regime": "Fear",
      "vix_range": "25-35",
      "market_mood": "Volatility",
      "behavior": "Sharp corrections, geopolitical stress",
      "strategy": "Buy puts, hedge aggressively",
      "color": "#E74C3C",
      "level": 30
    },
    {
      "regime": "Panic",
      "vix_range": "35+",
      "market_mood": "Crisis",
      "behavior": "Market crashes, extreme fear",
      "strategy": "Scale into quality stocks, contrarian plays",
      "color": "#C0392B",
      "level": 40
    }
  ]
}

# Extract data for plotting
regimes = [item['regime'] for item in data['vix_levels']]
levels = [item['level'] for item in data['vix_levels']]
colors = [item['color'] for item in data['vix_levels']]
vix_ranges = [item['vix_range'] for item in data['vix_levels']]
moods = [item['market_mood'] for item in data['vix_levels']]
behaviors = [item['behavior'] for item in data['vix_levels']]
strategies = [item['strategy'] for item in data['vix_levels']]

# Create clean y-axis labels with regime and range
y_labels = []
for i in range(len(regimes)):
    y_labels.append(f"{regimes[i]}<br>{vix_ranges[i]}")

# Create comprehensive hover text with all information
hover_text = []
for i in range(len(regimes)):
    hover_text.append(
        f"<b>{regimes[i]} ({vix_ranges[i]})</b><br>" +
        f"Market Mood: {moods[i]}<br>" +
        f"Behavior: {behaviors[i]}<br>" +
        f"Strategy: {strategies[i]}<br>" +
        f"VIX Level: {levels[i]}"
    )

# Create horizontal bar chart (thermometer style)
fig = go.Figure()

fig.add_trace(go.Bar(
    y=y_labels,
    x=levels,
    orientation='h',
    marker=dict(color=colors, line=dict(color='white', width=1)),
    hovertemplate='%{customdata}<extra></extra>',
    customdata=hover_text,
    showlegend=False,
    text=[f"{moods[i]}" for i in range(len(moods))],  # Show mood on bars
    textposition='inside',
    textfont=dict(color='white', size=11, family='Arial Black')
))

# Update layout for better spacing and cleaner appearance
fig.update_layout(
    title="VIX Trading Framework",
    xaxis_title="VIX Level",
    yaxis_title="Regime & Range",
    yaxis=dict(
        categoryorder='array', 
        categoryarray=y_labels[::-1],  # Reverse order for thermometer effect (high to low)
        tickfont=dict(size=10)
    ),
    xaxis=dict(range=[0, 42]),  # Adjust range to fit data better
    showlegend=False,
    plot_bgcolor='white',
    bargap=0.3  # Increase spacing between bars
)

# Update traces for better appearance
fig.update_traces(cliponaxis=False)

# Save the chart as both PNG and SVG
fig.write_image("vix_framework.png")
fig.write_image("vix_framework.svg", format="svg")

fig.show()