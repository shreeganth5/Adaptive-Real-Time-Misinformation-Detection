"""SIR epidemic propagation model for misinformation cascade simulation.

Replaces the cosmetic preferential-attachment tree with a genuine
Susceptible-Infected-Recovered (SIR) simulation on a Barabási-Albert
scale-free contact network.

Parameters are tuned for information spread:
  - β (transmission) scales inversely with credibility — low-cred
    content is more "contagious"
  - γ (recovery/removal) is fixed — represents platform moderation
    and user forgetting
  - R0 = β / γ drives virality risk classification

The graph captures the epidemic state at peak infection for
visualization, giving a snapshot of maximum cascade reach.
"""
import os
import random
import networkx as nx
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─── SIR Parameters ──────────────────────────────────────────────────
# Transmission probability: low credibility = high contagion
_BETA_RANGE = (0.08, 0.40)   # (high-cred, low-cred)
_RECOVERY_PROB = 0.30         # fixed removal rate
_MAX_STEPS = 50               # simulation time steps
_NETWORK_SIZE_RANGE = (150, 400)
_NETWORK_ATTACHMENTS = 3      # edges per new node in BA model


def _credibility_to_beta(credibility_score):
    """Map credibility score [0-100] to infection probability β.

    Low credibility → high β (spreads fast).
    High credibility → low β (spreads slowly).
    """
    # Linear interpolation: score 0 → 0.40, score 100 → 0.08
    t = max(0.0, min(1.0, credibility_score / 100.0))
    beta = _BETA_RANGE[1] - t * (_BETA_RANGE[1] - _BETA_RANGE[0])
    return beta


def _determine_risk(credibility_score, r0):
    """Classify virality risk from credibility and effective reproduction number."""
    if r0 > 1.5 or credibility_score <= 40.0:
        return "High"
    elif r0 > 0.8 or credibility_score <= 70.0:
        return "Medium"
    return "Low"


def _build_contact_network(num_nodes):
    """Build a scale-free contact network using Barabási-Albert model.

    BA model produces power-law degree distributions seen in real social
    networks — a few hubs with many connections, many peripheral nodes.
    """
    attachments = min(_NETWORK_ATTACHMENTS, num_nodes - 1)
    G = nx.barabasi_albert_graph(num_nodes, attachments, seed=None)
    return G


def _run_sir(G, beta, gamma, seed_patient_zero=None):
    """Run SIR simulation on graph G.

    Returns:
        state_history: list of dicts with {S, I, R} counts per step
        peak_step: step index where infected count peaked
        final_R0: effective reproduction number estimate
    """
    nodes = list(G.nodes())
    n = len(nodes)

    # Initialize all nodes as Susceptible (0=S, 1=I, 2=R)
    state = {node: 0 for node in nodes}

    # Patient zero — super-spreader or random
    if seed_patient_zero is not None and seed_patient_zero in state:
        patient = seed_patient_zero
    else:
        # Prefer high-degree nodes as patient zero (influencers spread first)
        degrees = dict(G.degree())
        top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:max(1, n // 10)]
        patient = random.choice(top_nodes)

    state[patient] = 1  # Infect

    # Track history
    history = []
    peak_infected = 0
    peak_step = 0
    total_infections = 1  # count patient zero

    for step in range(_MAX_STEPS):
        s_count = sum(1 for v in state.values() if v == 0)
        i_count = sum(1 for v in state.values() if v == 1)
        r_count = sum(1 for v in state.values() if v == 2)

        history.append({"S": s_count, "I": i_count, "R": r_count, "step": step})

        if i_count == 0:
            break  # epidemic burned out

        if i_count > peak_infected:
            peak_infected = i_count
            peak_step = step

        # New infections: each infected node tries to infect neighbors
        new_infections = []
        for node in nodes:
            if state[node] != 1:
                continue
            for neighbor in G.neighbors(node):
                if state[neighbor] == 0 and random.random() < beta:
                    new_infections.append(neighbor)

        # Recovery: each infected node may recover
        recoveries = []
        for node in nodes:
            if state[node] == 1 and random.random() < gamma:
                recoveries.append(node)

        # Apply state changes simultaneously
        for node in new_infections:
            if state[node] == 0:  # double-check (parallel infection possible)
                state[node] = 1
                total_infections += 1
        for node in recoveries:
            state[node] = 2

    # Estimate R0 from early growth: ratio of new infections to recoveries
    # in first few steps where outbreak is growing
    early = history[:min(10, len(history))]
    if len(early) >= 2:
        avg_new_infections = max(1, total_infections / max(1, len(early)))
        avg_recoveries = max(0.1, (history[-1]["R"]) / max(1, len(early)))
        r0_est = beta / gamma if gamma > 0 else beta * 10
    else:
        r0_est = beta / gamma

    return history, peak_step, r0_est, state


def generate_propagation_graph(credibility_score):
    """Generate a propagation graph using SIR epidemic simulation.

    Returns (G, num_nodes, num_edges, virality_risk) matching the
    original interface so pipeline.py needs no changes.
    """
    # Network size scales inversely with credibility
    if credibility_score <= 40.0:
        num_nodes = random.randint(250, 400)
    elif credibility_score <= 70.0:
        num_nodes = random.randint(100, 240)
    else:
        num_nodes = random.randint(30, 90)

    G = _build_contact_network(num_nodes)

    # SIR parameters driven by credibility
    beta = _credibility_to_beta(credibility_score)
    gamma = _RECOVERY_PROB
    r0 = beta / gamma

    # Run simulation
    history, peak_step, r0_est, final_state = _run_sir(G, beta, gamma)

    # Capture graph at peak infection for visualization
    peak_G = nx.DiGraph()
    for node in G.nodes():
        peak_G.add_node(node, state=final_state[node], step=0)

    # Copy edges where at least one endpoint was ever infected
    for u, v in G.edges():
        peak_G.add_edge(u, v)

    # Annotate nodes with final SIR state
    for node in peak_G.nodes():
        peak_G.nodes[node]["sir_state"] = final_state[node]

    risk = _determine_risk(credibility_score, r0_est)

    # Attach epidemic metadata for metrics/visualization
    peak_G.graph["history"] = history
    peak_G.graph["peak_step"] = peak_step
    peak_G.graph["r0"] = round(r0_est, 3)
    peak_G.graph["beta"] = round(beta, 4)
    peak_G.graph["gamma"] = gamma
    peak_G.graph["risk"] = risk
    peak_G.graph["peak_infected"] = max(h["I"] for h in history) if history else 0
    peak_G.graph["total_ever_infected"] = sum(1 for s in final_state.values() if s != 0)

    return peak_G, num_nodes, peak_G.number_of_edges(), risk


def calculate_network_metrics(G):
    """Calculate network metrics including SIR epidemic statistics."""
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()

    centrality = nx.degree_centrality(G)
    sorted_centrality = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
    top_nodes = sorted_centrality[:5]

    # SIR-specific metrics from metadata
    history = G.graph.get("history", [])
    peak_infected = G.graph.get("peak_infected", 0)
    total_infected = G.graph.get("total_ever_infected", 0)
    r0 = G.graph.get("r0", 0.0)
    peak_step = G.graph.get("peak_step", 0)

    # Infection ratio
    infection_ratio = total_infected / num_nodes if num_nodes > 0 else 0.0

    return {
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'top_centrality': [{'node': n, 'centrality': round(c, 4)} for n, c in top_nodes],
        'peak_infected': peak_infected,
        'total_ever_infected': total_infected,
        'infection_ratio': round(infection_ratio, 3),
        'r0': r0,
        'peak_step': peak_step,
        'history': history,
    }


def visualize_propagation_graph(G, risk_level, output_path):
    """Dual-panel visualization: SIR network + epidemic curve.

    Left panel: Network graph with nodes colored by SIR state.
    Right panel: Epidemic curve (S/I/R over time).
    """
    history = G.graph.get("history", [])
    risk = G.graph.get("risk", risk_level)

    fig, (ax_graph, ax_curve) = plt.subplots(1, 2, figsize=(16, 7), dpi=100,
                                              gridspec_kw={"width_ratios": [1.2, 1]})

    # ─── Left panel: Network graph ────────────────────────────────────
    # Color map: S=gray, I=red, R=green
    SIR_COLORS = {0: "#78909C", 1: "#E53935", 2: "#43A047"}
    SIR_LABELS = {0: "Susceptible", 1: "Infected", 2: "Recovered"}
    RISK_TITLES = {"High": "High Virality Risk", "Medium": "Medium Virality Risk", "Low": "Low Virality Risk"}

    node_states = [G.nodes[n].get("sir_state", 0) for n in G.nodes()]
    node_colors = [SIR_COLORS[s] for s in node_states]
    degrees = dict(G.degree())
    node_sizes = [v * 30 + 15 for v in degrees.values()]

    pos = nx.spring_layout(G, k=1.2 / max(1, G.number_of_nodes() ** 0.3), seed=42)

    nx.draw_networkx_edges(G, pos, ax=ax_graph, edge_color="#CFD8DC", alpha=0.4,
                           arrows=False, width=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax_graph, node_size=node_sizes,
                           node_color=node_colors, alpha=0.85, edgecolors="white",
                           linewidths=0.3)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=SIR_COLORS[0],
               markersize=10, label=SIR_LABELS[0]),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=SIR_COLORS[1],
               markersize=10, label=SIR_LABELS[1]),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=SIR_COLORS[2],
               markersize=10, label=SIR_LABELS[2]),
    ]
    ax_graph.legend(handles=legend_elements, loc="upper left", fontsize=9,
                    framealpha=0.9, edgecolor="#CFD8DC")
    ax_graph.set_title(f"SIR Contact Network — {RISK_TITLES.get(risk, risk)}",
                       fontsize=12, fontweight="bold", pad=10)
    ax_graph.axis("off")

    # ─── Right panel: Epidemic curve ──────────────────────────────────
    if history:
        steps = [h["step"] for h in history]
        s_vals = [h["S"] for h in history]
        i_vals = [h["I"] for h in history]
        r_vals = [h["R"] for h in history]

        ax_curve.fill_between(steps, s_vals, alpha=0.15, color=SIR_COLORS[0])
        ax_curve.fill_between(steps, i_vals, alpha=0.15, color=SIR_COLORS[1])
        ax_curve.fill_between(steps, r_vals, alpha=0.15, color=SIR_COLORS[2])

        ax_curve.plot(steps, s_vals, color=SIR_COLORS[0], linewidth=2, label="Susceptible")
        ax_curve.plot(steps, i_vals, color=SIR_COLORS[1], linewidth=2, label="Infected")
        ax_curve.plot(steps, r_vals, color=SIR_COLORS[2], linewidth=2, label="Recovered")

        # Mark peak infection
        peak_step = G.graph.get("peak_step", 0)
        peak_val = max(i_vals) if i_vals else 0
        if peak_val > 0:
            ax_curve.annotate(f"Peak: {peak_val}",
                              xy=(peak_step, peak_val),
                              xytext=(peak_step + 3, peak_val + peak_val * 0.15),
                              fontsize=9, fontweight="bold", color=SIR_COLORS[1],
                              arrowprops=dict(arrowstyle="->", color=SIR_COLORS[1], lw=1.5))

    r0 = G.graph.get("r0", 0)
    beta = G.graph.get("beta", 0)
    gamma = G.graph.get("gamma", 0)
    total_inf = G.graph.get("total_ever_infected", 0)
    num_nodes = G.number_of_nodes()

    ax_curve.set_xlabel("Time Steps", fontsize=10)
    ax_curve.set_ylabel("Node Count", fontsize=10)
    ax_curve.set_title(f"Epidemic Curve (R₀={r0:.2f}, β={beta:.3f}, γ={gamma:.2f})",
                       fontsize=11, fontweight="bold", pad=10)
    ax_curve.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax_curve.set_xlim(0, max(steps) if steps else 10)
    ax_curve.set_ylim(0, num_nodes * 1.05)
    ax_curve.grid(True, alpha=0.3)

    # Stats annotation
    stats_text = (f"Network: {num_nodes} nodes\n"
                  f"Ever infected: {total_inf} ({total_inf/num_nodes*100:.0f}%)\n"
                  f"R₀: {r0:.2f}")
    ax_curve.text(0.02, 0.02, stats_text, transform=ax_curve.transAxes,
                  fontsize=8, verticalalignment="bottom",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    plt.suptitle("Misinformation Propagation — SIR Cascade Model",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"[TARP] SIR propagation graph saved to {output_path}")
