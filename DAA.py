import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import random
import time
import itertools
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from functools import partial

# =========================================================
# MATPLOTLIB STYLE
# =========================================================

plt.rcParams.update({
    "figure.facecolor":  "#0D1117",
    "axes.facecolor":    "#161B22",
    "axes.edgecolor":    "#30363D",
    "axes.labelcolor":   "#E6EDF3",
    "text.color":        "#E6EDF3",
    "xtick.color":       "#8B949E",
    "ytick.color":       "#8B949E",
    "grid.color":        "#21262D",
    "grid.linewidth":    0.8,
    "legend.facecolor":  "#161B22",
    "legend.edgecolor":  "#30363D",
    "legend.labelcolor": "#E6EDF3",
    "font.family":       "monospace",
    "figure.dpi":        100,
})

# =========================================================
# DATASET LOADER
# =========================================================

def load_real_dataset(file_path):
    G = nx.DiGraph()
    with open(file_path, "r") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 2:
                u = int(parts[0])
                v = int(parts[1])
                G.add_edge(u, v)
    return G

# =========================================================
# INDEPENDENT CASCADE MODEL
# =========================================================

def independent_cascade(G, seeds, infection_prob=0.2):
    infected = set()
    newly_infected = set()
    for seed in seeds:
        if seed in G.nodes():
            infected.add(seed)
            newly_infected.add(seed)
    while newly_infected:
        next_infected = set()
        for node in newly_infected:
            if node not in G:
                continue
            for neighbor in G.neighbors(node):
                if neighbor not in infected:
                    if random.random() < infection_prob:
                        next_infected.add(neighbor)
        newly_infected = next_infected
        infected.update(newly_infected)
    return infected

# =========================================================
# BFS
# =========================================================

def bfs_spread(G, source):
    visited = set()
    queue = [source]
    while queue:
        node = queue.pop(0)
        if node not in visited:
            visited.add(node)
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    queue.append(neighbor)
    return visited

# =========================================================
# DFS
# =========================================================

def dfs_spread(G, source):
    visited = set()
    stack = [source]
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    stack.append(neighbor)
    return visited

# =========================================================
# CENTRALITY ANALYSIS
# =========================================================

def degree_centrality_nodes(G, top_k=5):
    centrality = nx.degree_centrality(G)
    sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
    return [node for node, _ in sorted_nodes[:top_k]]

# =========================================================
# GREEDY BLOCKING
# =========================================================

def greedy_blocking(G, seeds, k=5):
    blocked_nodes = []
    baseline_infected = len(independent_cascade(G, seeds))
    temp_graph = G.copy()
    for _ in range(k):
        best_node = None
        best_reduction = -1
        for node in list(temp_graph.nodes()):
            test_graph = temp_graph.copy()
            if node in test_graph:
                test_graph.remove_node(node)
            infected = len(independent_cascade(test_graph, seeds))
            reduction = baseline_infected - infected
            if reduction > best_reduction:
                best_reduction = reduction
                best_node = node
        if best_node is not None:
            blocked_nodes.append(best_node)
            if best_node in temp_graph:
                temp_graph.remove_node(best_node)
    return blocked_nodes

# =========================================================
# APPROXIMATE VERTEX COVER
# =========================================================

def approx_vertex_cover(G):
    cover = set()
    edges = set(G.edges())
    while edges:
        u, v = edges.pop()
        cover.add(u)
        cover.add(v)
        edges = set(
            (a, b) for a, b in edges
            if a != u and a != v and b != u and b != v
        )
    return cover

# =========================================================
# HELPER: DRAW EXPLANATION PANEL
# =========================================================

def add_explanation_panel(fig, title_text, lines, color_legend=None):
    """
    Adds a styled explanation text box below the main plot axes.
    """
    explanation = "\n".join(lines)
    fig.text(
        0.01, 0.01, explanation,
        fontsize=9,
        color="#C9D1D9",
        va="bottom",
        ha="left",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.6",
            facecolor="#161B22",
            edgecolor="#30363D",
            alpha=0.95,
        ),
        wrap=True,
        transform=fig.transFigure,
        zorder=10,
    )

# =========================================================
# HELPER: STYLED FIGURE
# =========================================================

def make_figure(title):
    fig = plt.figure(figsize=(13, 9))
    fig.patch.set_facecolor("#0D1117")
    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
        color="#58A6FF",
        fontfamily="monospace",
        y=0.98,
    )
    return fig

# =========================================================
# HELPER: DRAW GRAPH ON AX
# =========================================================

def draw_graph_on_ax(ax, G, pos, node_colors, title, node_size=420, alpha_edge=0.4):
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        alpha=alpha_edge,
        arrows=True,
        edge_color="#444C56",
        arrowsize=10,
        connectionstyle="arc3,rad=0.05",
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_size,
        linewidths=1.2,
        edgecolors="#30363D",
    )
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=7,
        font_color="#E6EDF3",
        font_family="monospace",
    )
    ax.set_title(title, color="#8B949E", fontsize=10, pad=8, fontfamily="monospace")
    ax.set_facecolor("#161B22")
    ax.axis("off")

# =========================================================
# GLOBAL GRAPH
# =========================================================

G = None

# =========================================================
# LOAD DATASET
# =========================================================

def load_dataset():
    global G
    file_path = filedialog.askopenfilename(
        title="Select Dataset",
        filetypes=[("Text Files", "*.txt")]
    )
    if file_path:
        try:
            G = load_real_dataset(file_path)
            output_box.configure(state="normal")
            output_box.delete(1.0, tk.END)
            insert_header("DATASET LOADED")
            insert_kv("Nodes", G.number_of_nodes())
            insert_kv("Edges", G.number_of_edges())
            insert_kv("Directed", "Yes")
            insert_kv("Avg Degree", f"{sum(d for _, d in G.degree()) / G.number_of_nodes():.2f}")
            status_var.set(f"✓  Loaded  ·  {G.number_of_nodes()} nodes  ·  {G.number_of_edges()} edges")
        except Exception as e:
            messagebox.showerror("Error", str(e))

# =========================================================
# RUN SIMULATION
# =========================================================

def run_simulation():
    global G
    if G is None:
        messagebox.showwarning("Warning", "Please load a dataset first.")
        return
    try:
        seeds = random.sample(list(G.nodes()), min(3, len(G.nodes())))
        start = time.time()
        infected = independent_cascade(G, seeds)
        runtime = time.time() - start

        influential_nodes = degree_centrality_nodes(G)
        blocked_nodes = greedy_blocking(G, seeds)
        spread_pct = len(infected) / G.number_of_nodes() * 100

        output_box.configure(state="normal")
        output_box.delete(1.0, tk.END)
        insert_header("SIMULATION RESULTS")
        insert_kv("Seed Nodes", seeds)
        insert_kv("Total Nodes", G.number_of_nodes())
        insert_kv("Infected Nodes", len(infected))
        insert_kv("Spread %", f"{spread_pct:.1f}%")
        insert_divider()
        insert_kv("Top Influential Nodes", influential_nodes)
        insert_kv("Blocked Nodes (Greedy)", blocked_nodes)
        insert_divider()
        insert_kv("IC Runtime", f"{runtime:.4f}s")

        cover = approx_vertex_cover(G)
        insert_kv("Vertex Cover Size", len(cover))
        status_var.set(f"✓  Simulation done  ·  {spread_pct:.1f}% infected  ·  {runtime:.4f}s")
    except Exception as e:
        messagebox.showerror("Error", str(e))

# =========================================================
# ORIGINAL GRAPH
# =========================================================

def show_original_graph():
    global G
    if G is None:
        messagebox.showwarning("Warning", "Load a dataset first.")
        return

    fig = make_figure("Social Network — Full Graph Structure")
    ax = fig.add_axes([0.02, 0.22, 0.96, 0.72])

    pos = nx.spring_layout(G, seed=42)
    deg = dict(G.degree())
    max_deg = max(deg.values()) if deg else 1
    node_colors = [
        plt.cm.plasma(0.2 + 0.7 * (deg[n] / max_deg))
        for n in G.nodes()
    ]

    draw_graph_on_ax(ax, G, pos, node_colors, "Node color = degree (brighter = higher degree)")

    # Color bar legend proxy
    patches = [
        mpatches.Patch(color=plt.cm.plasma(0.2), label="Low degree"),
        mpatches.Patch(color=plt.cm.plasma(0.9), label="High degree"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=8)

    add_explanation_panel(fig, "Original Graph", [
        "WHAT YOU ARE SEEING",
        f"  This is your loaded social network with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.",
        "  Arrows show the direction of potential information (or misinformation) flow.",
        "  Node brightness reflects degree — brighter nodes have more connections",
        "  and are therefore more powerful spreaders of fake news.",
        "",
        "WHY THIS MATTERS",
        "  Understanding network topology is step 1. High-degree hubs are both",
        "  the most dangerous spreaders AND the most valuable nodes to monitor or block.",
    ])

    fig.tight_layout(rect=[0, 0.22, 1, 0.97])
    plt.show()

# =========================================================
# BFS GRAPH
# =========================================================

def show_bfs_graph():
    global G
    if G is None:
        messagebox.showwarning("Warning", "Load a dataset first.")
        return

    source = list(G.nodes())[0]
    bfs_nodes = bfs_spread(G, source)
    unreachable = set(G.nodes()) - bfs_nodes

    fig = make_figure("BFS Spread — Breadth-First Fake News Propagation")
    ax = fig.add_axes([0.02, 0.22, 0.96, 0.72])

    pos = nx.spring_layout(G, seed=42)
    colors = []
    for node in G.nodes():
        if node == source:
            colors.append("#F78166")        # Source = vivid red-orange
        elif node in bfs_nodes:
            colors.append("#3FB950")        # Reached = green
        else:
            colors.append("#30363D")        # Unreachable = dark gray

    draw_graph_on_ax(ax, G, pos, colors, f"Source node: {source}  ·  BFS explores level by level")

    patches = [
        mpatches.Patch(color="#F78166", label=f"Source (node {source})"),
        mpatches.Patch(color="#3FB950", label=f"Reached by BFS ({len(bfs_nodes)} nodes)"),
        mpatches.Patch(color="#30363D", label=f"Unreachable ({len(unreachable)} nodes)"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=8)

    add_explanation_panel(fig, "BFS", [
        "WHAT YOU ARE SEEING",
        f"  BFS (Breadth-First Search) starts at node {source} and explores ALL immediate neighbors",
        "  before moving further. Think of it as a ripple spreading outward in rings.",
        f"  Green nodes ({len(bfs_nodes)}) are reachable. Gray nodes ({len(unreachable)}) are cut off from the source.",
        "",
        "HOW BFS MODELS FAKE NEWS",
        "  BFS represents viral spread through direct social circles first — your friends,",
        "  then friends-of-friends. It reveals REACHABILITY: which users can theoretically",
        "  be exposed to the misinformation given enough time.",
        "",
        "TIME COMPLEXITY:  O(V + E)  where V = nodes, E = edges",
    ])

    fig.tight_layout(rect=[0, 0.22, 1, 0.97])
    plt.show()

# =========================================================
# DFS GRAPH
# =========================================================

def show_dfs_graph():
    global G
    if G is None:
        messagebox.showwarning("Warning", "Load a dataset first.")
        return

    source = list(G.nodes())[0]
    dfs_nodes = dfs_spread(G, source)
    unreachable = set(G.nodes()) - dfs_nodes

    fig = make_figure("DFS Spread — Depth-First Fake News Propagation")
    ax = fig.add_axes([0.02, 0.22, 0.96, 0.72])

    pos = nx.spring_layout(G, seed=42)
    colors = []
    for node in G.nodes():
        if node == source:
            colors.append("#F78166")
        elif node in dfs_nodes:
            colors.append("#D2A8FF")        # Purple = DFS
        else:
            colors.append("#30363D")

    draw_graph_on_ax(ax, G, pos, colors, f"Source node: {source}  ·  DFS dives deep along each path")

    patches = [
        mpatches.Patch(color="#F78166", label=f"Source (node {source})"),
        mpatches.Patch(color="#D2A8FF", label=f"Reached by DFS ({len(dfs_nodes)} nodes)"),
        mpatches.Patch(color="#30363D", label=f"Unreachable ({len(unreachable)} nodes)"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=8)

    add_explanation_panel(fig, "DFS", [
        "WHAT YOU ARE SEEING",
        f"  DFS (Depth-First Search) starts at node {source} and follows ONE path as deep as possible",
        "  before backtracking to explore other branches.",
        f"  Purple nodes ({len(dfs_nodes)}) are reachable via DFS. Gray nodes ({len(unreachable)}) are disconnected.",
        "",
        "HOW DFS MODELS FAKE NEWS",
        "  DFS simulates how misinformation can travel through long chains of influence —",
        "  e.g., a fringe account re-shares to another fringe account, deep into echo chambers.",
        "  Useful for detecting long-range propagation paths and influence chains.",
        "",
        "BFS vs DFS:  Both reach the same nodes in a connected graph, but via different paths.",
        "TIME COMPLEXITY:  O(V + E)  where V = nodes, E = edges",
    ])

    fig.tight_layout(rect=[0, 0.22, 1, 0.97])
    plt.show()

# =========================================================
# INFECTION GRAPH
# =========================================================

def show_infection_graph():
    global G
    if G is None:
        messagebox.showwarning("Warning", "Load a dataset first.")
        return

    seeds = random.sample(list(G.nodes()), min(3, len(G.nodes())))
    infected = independent_cascade(G, seeds)
    not_infected = set(G.nodes()) - infected
    spread_pct = len(infected) / G.number_of_nodes() * 100

    fig = make_figure("Independent Cascade — Probabilistic Fake News Infection")
    ax = fig.add_axes([0.02, 0.22, 0.96, 0.72])

    pos = nx.spring_layout(G, seed=42)
    colors = []
    for node in G.nodes():
        if node in seeds:
            colors.append("#F78166")        # Seed = bright red
        elif node in infected:
            colors.append("#FF7B72")        # Infected = lighter red
        else:
            colors.append("#388BFD")        # Safe = blue

    draw_graph_on_ax(
        ax, G, pos, colors,
        f"Seeds: {seeds}  ·  Infection prob: 20%  ·  {spread_pct:.1f}% of network exposed"
    )

    patches = [
        mpatches.Patch(color="#F78166", label=f"Seed nodes {seeds}"),
        mpatches.Patch(color="#FF7B72", label=f"Infected ({len(infected)} nodes, {spread_pct:.1f}%)"),
        mpatches.Patch(color="#388BFD", label=f"Not infected ({len(not_infected)} nodes)"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=8)

    add_explanation_panel(fig, "IC Model", [
        "WHAT YOU ARE SEEING",
        f"  The Independent Cascade (IC) model simulates realistic fake news spreading.",
        f"  {len(seeds)} seed nodes (bright red) are the initial spreaders — the original fake news posters.",
        f"  Each infected node has a 20% chance of infecting each of its neighbors.",
        f"  Result: {len(infected)} nodes ({spread_pct:.1f}%) were exposed in this simulation run.",
        "",
        "WHY PROBABILISTIC?",
        "  Real social sharing is NOT guaranteed. The IC model captures the randomness of",
        "  whether someone actually shares a post. Run it multiple times — results will vary.",
        "  This is a Monte Carlo simulation of misinformation spread.",
        "",
        "NOTE:  Each run produces different results due to randomness (p=0.2 per edge).",
    ])

    fig.tight_layout(rect=[0, 0.22, 1, 0.97])
    plt.show()

# =========================================================
# CENTRALITY GRAPH
# =========================================================

def show_centrality_graph():
    global G
    if G is None:
        messagebox.showwarning("Warning", "Load a dataset first.")
        return

    centrality = nx.degree_centrality(G)
    top_k = 5
    influential = degree_centrality_nodes(G, top_k=top_k)
    non_influential = [n for n in G.nodes() if n not in influential]

    fig = make_figure("Degree Centrality — Identifying Super-Spreaders")

    # Main graph axes + bar chart
    ax_graph = fig.add_axes([0.02, 0.22, 0.65, 0.72])
    ax_bar   = fig.add_axes([0.70, 0.30, 0.28, 0.55])

    pos = nx.spring_layout(G, seed=42)
    colors = []
    sizes  = []
    for node in G.nodes():
        if node in influential:
            colors.append("#F0883E")
            sizes.append(800)
        else:
            c_val = centrality[node]
            colors.append(plt.cm.Greys(0.3 + 0.4 * c_val))
            sizes.append(300)

    nx.draw_networkx_edges(G, pos, ax=ax_graph, alpha=0.3, arrows=True, edge_color="#444C56", arrowsize=8)
    nx.draw_networkx_nodes(G, pos, ax=ax_graph, node_color=colors, node_size=sizes, linewidths=1.5, edgecolors="#30363D")
    nx.draw_networkx_labels(G, pos, ax=ax_graph, font_size=7, font_color="#E6EDF3", font_family="monospace")
    ax_graph.set_facecolor("#161B22")
    ax_graph.axis("off")
    ax_graph.set_title(f"Orange = Top {top_k} degree-central nodes (super-spreaders)", color="#8B949E", fontsize=9, pad=6)

    # Bar chart of top nodes
    top_scores = [(n, centrality[n]) for n in influential]
    top_scores.sort(key=lambda x: x[1], reverse=True)
    bar_labels = [str(n) for n, _ in top_scores]
    bar_values = [v for _, v in top_scores]
    bar_colors = ["#F0883E"] * len(bar_labels)

    bars = ax_bar.barh(bar_labels, bar_values, color=bar_colors, edgecolor="#30363D", height=0.55)
    ax_bar.set_xlabel("Degree Centrality", fontsize=8)
    ax_bar.set_title(f"Top {top_k} Nodes", fontsize=9, color="#8B949E")
    ax_bar.set_facecolor("#161B22")
    ax_bar.invert_yaxis()
    for bar, val in zip(bars, bar_values):
        ax_bar.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=7, color="#C9D1D9")

    add_explanation_panel(fig, "Centrality", [
        "WHAT YOU ARE SEEING",
        f"  Degree centrality measures how many connections a node has relative to all possible connections.",
        f"  The top {top_k} super-spreaders are highlighted in orange — these are the nodes that,",
        f"  if they share fake news, can reach the most people in a single hop.",
        f"  The bar chart ranks them by centrality score.",
        "",
        "CONTAINMENT INSIGHT",
        "  Monitoring or suspending these {top_k} nodes could significantly slow fake news spread.",
        "  High-centrality nodes are 'information hubs' — fact-checking their posts first is critical.",
    ])

    plt.show()

# =========================================================
# BLOCKING GRAPH
# =========================================================

def show_blocking_graph():
    global G
    if G is None:
        messagebox.showwarning("Warning", "Load a dataset first.")
        return

    seeds = random.sample(list(G.nodes()), min(3, len(G.nodes())))

    # Before blocking
    infected_before = independent_cascade(G, seeds)

    blocked = greedy_blocking(G, seeds)

    # After blocking
    G_blocked = G.copy()
    for node in blocked:
        if node in G_blocked:
            G_blocked.remove_node(node)
    infected_after = independent_cascade(G_blocked, [s for s in seeds if s in G_blocked])

    reduction = len(infected_before) - len(infected_after)
    pct_before = len(infected_before) / G.number_of_nodes() * 100
    pct_after  = len(infected_after)  / G.number_of_nodes() * 100

    fig = make_figure("Greedy Blocking — Containment Strategy Comparison")

    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    pos = nx.spring_layout(G, seed=42)

    # --- Before ---
    colors_before = []
    for node in G.nodes():
        if node in seeds:
            colors_before.append("#F78166")
        elif node in infected_before:
            colors_before.append("#FF7B72")
        elif node in blocked:
            colors_before.append("#000000")
        else:
            colors_before.append("#388BFD")
    draw_graph_on_ax(ax1, G, pos, colors_before,
                     f"BEFORE Blocking  ·  {len(infected_before)} infected ({pct_before:.1f}%)")

    # --- After ---
    colors_after = []
    for node in G.nodes():
        if node in blocked:
            colors_after.append("#1C2128")    # blacked out
        elif node in seeds and node not in blocked:
            colors_after.append("#F78166")
        elif node in infected_after:
            colors_after.append("#FF7B72")
        else:
            colors_after.append("#388BFD")
    draw_graph_on_ax(ax2, G, pos, colors_after,
                     f"AFTER Blocking  ·  {len(infected_after)} infected ({pct_after:.1f}%)")

    patches = [
        mpatches.Patch(color="#F78166", label="Seed node"),
        mpatches.Patch(color="#FF7B72", label="Infected"),
        mpatches.Patch(color="#388BFD", label="Safe"),
        mpatches.Patch(color="#1C2128", label=f"Blocked ({len(blocked)} nodes)"),
    ]
    ax2.legend(handles=patches, loc="lower right", fontsize=8)

    add_explanation_panel(fig, "Blocking", [
        "WHAT YOU ARE SEEING",
        f"  LEFT: Infection spread with NO intervention — {len(infected_before)} nodes exposed ({pct_before:.1f}%).",
        f"  RIGHT: After greedily blocking the {len(blocked)} highest-impact nodes — {len(infected_after)} exposed ({pct_after:.1f}%).",
        f"  The greedy algorithm reduced exposure by {reduction} nodes (saved {pct_before - pct_after:.1f}% of the network).",
        "",
        "HOW GREEDY BLOCKING WORKS",
        "  At each step, the algorithm removes the single node that causes the greatest reduction",
        "  in IC-model spread. It repeats this k=5 times. This is a heuristic — not optimal —",
        "  but it runs in polynomial time and performs well in practice.",
        "",
        f"  Blocked nodes: {blocked}",
    ])

    fig.tight_layout(rect=[0, 0.22, 1, 0.97])
    plt.show()

# =========================================================
# RUNTIME ANALYSIS  (comprehensive — all algorithms)
# =========================================================

def show_runtime_graph():
    sizes = [30, 60, 100, 150, 200, 300]

    bfs_times   = []
    dfs_times   = []
    ic_times    = []
    cent_times  = []
    cover_times = []

    status_var.set("⏳  Running runtime analysis across all algorithms…")
    root.update_idletasks()

    for size in sizes:
        temp_G = nx.barabasi_albert_graph(size, 3).to_directed()
        source = list(temp_G.nodes())[0]
        seeds  = random.sample(list(temp_G.nodes()), min(3, size))

        t = time.time(); bfs_spread(temp_G, source);           bfs_times.append(time.time() - t)
        t = time.time(); dfs_spread(temp_G, source);           dfs_times.append(time.time() - t)
        t = time.time(); independent_cascade(temp_G, seeds);   ic_times.append(time.time() - t)
        t = time.time(); degree_centrality_nodes(temp_G);      cent_times.append(time.time() - t)
        t = time.time(); approx_vertex_cover(temp_G);          cover_times.append(time.time() - t)

    status_var.set("✓  Runtime analysis complete")

    fig = make_figure("Runtime Analysis — All Algorithms vs Graph Size")
    fig.set_size_inches(14, 9)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.38,
                           left=0.06, right=0.97, top=0.90, bottom=0.10)

    ax_all  = fig.add_subplot(gs[0, :])   # Full-width combined chart
    ax_bfs  = fig.add_subplot(gs[1, 0])
    ax_dfs  = fig.add_subplot(gs[1, 1])
    ax_ic   = fig.add_subplot(gs[1, 2])

    palette = {
        "BFS":        "#3FB950",
        "DFS":        "#D2A8FF",
        "IC Model":   "#FF7B72",
        "Centrality": "#F0883E",
        "Vtx Cover":  "#58A6FF",
    }

    def plot_line(ax, y, label, color, marker="o"):
        ax.plot(sizes, [v * 1000 for v in y], marker=marker,
                linewidth=2, color=color, label=label, markersize=5)

    # Combined
    plot_line(ax_all, bfs_times,   "BFS",        palette["BFS"])
    plot_line(ax_all, dfs_times,   "DFS",        palette["DFS"])
    plot_line(ax_all, ic_times,    "IC Model",   palette["IC Model"])
    plot_line(ax_all, cent_times,  "Centrality", palette["Centrality"])
    plot_line(ax_all, cover_times, "Vtx Cover",  palette["Vtx Cover"])
    ax_all.set_xlabel("Graph Size (nodes)", fontsize=9)
    ax_all.set_ylabel("Runtime (ms)", fontsize=9)
    ax_all.set_title("All Algorithms — Combined Comparison", color="#8B949E", fontsize=10)
    ax_all.legend(fontsize=8, ncol=5)
    ax_all.grid(True, alpha=0.4)
    ax_all.set_facecolor("#161B22")

    # Individual zoom plots
    for ax, times, label, color, complexity in [
        (ax_bfs, bfs_times,  "BFS",      palette["BFS"],      "O(V+E)"),
        (ax_dfs, dfs_times,  "DFS",      palette["DFS"],      "O(V+E)"),
        (ax_ic,  ic_times,   "IC Model", palette["IC Model"], "O(k·V·E)"),
    ]:
        ax.plot(sizes, [v * 1000 for v in times], marker="o",
                linewidth=2, color=color, markersize=5)
        ax.fill_between(sizes, [v * 1000 for v in times], alpha=0.15, color=color)
        ax.set_title(f"{label}  [{complexity}]", color="#8B949E", fontsize=9)
        ax.set_xlabel("Nodes", fontsize=8)
        ax.set_ylabel("ms", fontsize=8)
        ax.grid(True, alpha=0.4)
        ax.set_facecolor("#161B22")

    # Annotation
    fig.text(
        0.06, 0.02,
        "RUNTIME SUMMARY\n"
        "  BFS & DFS:      O(V+E) — scale linearly, fastest traversal algorithms.\n"
        "  IC Model:       O(k·V·E) — each of k trials propagates through edges; heavier on large graphs.\n"
        "  Degree Centrality: O(V+E) — fast via NetworkX; practical for real-time monitoring.\n"
        "  Vertex Cover:   O(E) approx — the 2-approximation is fast; exact cover is NP-hard.\n"
        "  Greedy Blocking: O(k·MC·V) — slowest due to repeated IC simulation; excluded from chart (heavy).",
        fontsize=8.5,
        color="#C9D1D9",
        fontfamily="monospace",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#161B22", edgecolor="#30363D"),
        transform=fig.transFigure,
    )

    plt.show()

# =========================================================
# OUTPUT BOX HELPERS
# =========================================================

ACCENT   = "#58A6FF"
DIM      = "#8B949E"
BRIGHT   = "#E6EDF3"
WARN     = "#F0883E"

def insert_header(text):
    output_box.insert(tk.END, f"\n{'━'*52}\n", "dim")
    output_box.insert(tk.END, f"  {text}\n", "accent")
    output_box.insert(tk.END, f"{'━'*52}\n\n", "dim")

def insert_kv(key, value):
    output_box.insert(tk.END, f"  {key:<24}", "dim")
    output_box.insert(tk.END, f"{value}\n", "bright")

def insert_divider():
    output_box.insert(tk.END, f"\n  {'─'*46}\n\n", "dim")

# =========================================================
# GUI
# =========================================================

root = tk.Tk()
root.title("Fake News Propagation Containment System")
root.geometry("1280x860")
root.configure(bg="#0D1117")
root.resizable(True, True)

# ---------- FONTS ----------
FONT_TITLE  = ("Consolas", 22, "bold")
FONT_SUB    = ("Consolas", 10)
FONT_BTN    = ("Consolas", 10, "bold")
FONT_OUTPUT = ("Consolas", 11)

# ---------- HEADER ----------
header_frame = tk.Frame(root, bg="#161B22", bd=0)
header_frame.pack(fill=tk.X, padx=0, pady=0)

tk.Label(
    header_frame,
    text="⬡  FNPCS",
    font=("Consolas", 14, "bold"),
    bg="#161B22", fg="#58A6FF",
    padx=16, pady=12,
).pack(side=tk.LEFT)

tk.Label(
    header_frame,
    text="Fake News Propagation & Containment System",
    font=("Consolas", 13),
    bg="#161B22", fg="#8B949E",
    pady=12,
).pack(side=tk.LEFT)

tk.Label(
    header_frame,
    text="v2.0",
    font=("Consolas", 9),
    bg="#161B22", fg="#30363D",
    padx=16,
).pack(side=tk.RIGHT)

# ---------- SEPARATOR ----------
sep = tk.Frame(root, bg="#21262D", height=1)
sep.pack(fill=tk.X)

# ---------- MAIN CONTENT ----------
main = tk.Frame(root, bg="#0D1117")
main.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

# ---- LEFT SIDEBAR ----
sidebar = tk.Frame(main, bg="#161B22", width=220)
sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=0, pady=0)
sidebar.pack_propagate(False)

def section_label(parent, text):
    tk.Label(
        parent, text=text,
        font=("Consolas", 8, "bold"),
        bg="#161B22", fg="#30363D",
        anchor="w", padx=14
    ).pack(fill=tk.X, pady=(14, 2))

def sidebar_btn(parent, text, icon, command, color="#58A6FF"):
    f = tk.Frame(parent, bg="#161B22", cursor="hand2")
    f.pack(fill=tk.X, padx=8, pady=2)

    inner = tk.Frame(f, bg="#1C2128", bd=0)
    inner.pack(fill=tk.X)

    tk.Label(inner, text=icon, font=("Consolas", 12), bg="#1C2128", fg=color,
             padx=10, pady=8).pack(side=tk.LEFT)
    tk.Label(inner, text=text, font=("Consolas", 10), bg="#1C2128", fg="#C9D1D9",
             anchor="w").pack(side=tk.LEFT, fill=tk.X, expand=True)

    def on_enter(e):   inner.configure(bg="#21262D"); lbl1.configure(bg="#21262D"); lbl2.configure(bg="#21262D")
    def on_leave(e):   inner.configure(bg="#1C2128"); lbl1.configure(bg="#1C2128"); lbl2.configure(bg="#1C2128")
    def on_click(e):   command()

    lbl1 = inner.winfo_children()[0]
    lbl2 = inner.winfo_children()[1]

    inner.bind("<Enter>",  on_enter)
    inner.bind("<Leave>",  on_leave)
    inner.bind("<Button-1>", on_click)
    lbl1.bind("<Enter>",  on_enter)
    lbl1.bind("<Leave>",  on_leave)
    lbl1.bind("<Button-1>", on_click)
    lbl2.bind("<Enter>",  on_enter)
    lbl2.bind("<Leave>",  on_leave)
    lbl2.bind("<Button-1>", on_click)

    return f

section_label(sidebar, "DATA")
sidebar_btn(sidebar, "Load Dataset",    "📂", load_dataset,       "#58A6FF")
sidebar_btn(sidebar, "Run Simulation",  "▶", run_simulation,      "#3FB950")

section_label(sidebar, "GRAPH VIEWS")
sidebar_btn(sidebar, "Original Graph",  "◉", show_original_graph, "#58A6FF")
sidebar_btn(sidebar, "BFS Spread",      "⟳", show_bfs_graph,      "#3FB950")
sidebar_btn(sidebar, "DFS Spread",      "↓", show_dfs_graph,      "#D2A8FF")
sidebar_btn(sidebar, "IC Infection",    "🦠", show_infection_graph,"#FF7B72")

section_label(sidebar, "ANALYSIS")
sidebar_btn(sidebar, "Centrality Map",  "★", show_centrality_graph,"#F0883E")
sidebar_btn(sidebar, "Blocking Plan",   "🛡", show_blocking_graph,  "#3FB950")
sidebar_btn(sidebar, "Runtime Charts",  "📈", show_runtime_graph,   "#58A6FF")

# Quick-stats panel at the bottom of sidebar
tk.Frame(sidebar, bg="#21262D", height=1).pack(fill=tk.X, pady=8)
stats_lbl = tk.Label(
    sidebar,
    text="No dataset loaded",
    font=("Consolas", 8),
    bg="#161B22", fg="#8B949E",
    wraplength=200, justify="left",
    padx=14, pady=6,
)
stats_lbl.pack(fill=tk.X)

# ---- RIGHT CONTENT AREA ----
right = tk.Frame(main, bg="#0D1117")
right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

# Output header
out_header = tk.Frame(right, bg="#161B22")
out_header.pack(fill=tk.X)
tk.Label(out_header, text="  OUTPUT CONSOLE", font=("Consolas", 9, "bold"),
         bg="#161B22", fg="#8B949E", pady=6, anchor="w").pack(side=tk.LEFT)
tk.Label(out_header, text="results / logs  ", font=("Consolas", 8),
         bg="#161B22", fg="#30363D").pack(side=tk.RIGHT)

# Output box
output_box = scrolledtext.ScrolledText(
    right,
    bg="#0D1117", fg="#C9D1D9",
    insertbackground="#58A6FF",
    font=FONT_OUTPUT,
    relief=tk.FLAT,
    bd=0,
    padx=12, pady=12,
    selectbackground="#1C2128",
    selectforeground="#E6EDF3",
)
output_box.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

# Text tags
output_box.tag_configure("accent", foreground="#58A6FF", font=("Consolas", 11, "bold"))
output_box.tag_configure("dim",    foreground="#444C56")
output_box.tag_configure("bright", foreground="#E6EDF3")
output_box.tag_configure("warn",   foreground="#F0883E")

# Welcome message
output_box.insert(tk.END, "\n")
insert_header("WELCOME")
output_box.insert(tk.END, "  Fake News Propagation & Containment System\n\n", "accent")
output_box.insert(tk.END, "  1. Load a dataset (.txt edge list)\n", "bright")
output_box.insert(tk.END, "  2. Run Simulation to see IC spread\n", "bright")
output_box.insert(tk.END, "  3. Explore graph views in the sidebar\n", "bright")
output_box.insert(tk.END, "  4. Check Runtime Charts for complexity analysis\n\n", "bright")
output_box.insert(tk.END, "  Each graph window includes a full explanation\n", "dim")
output_box.insert(tk.END, "  of what is shown and why it matters.\n", "dim")

# ---------- STATUS BAR ----------
status_bar = tk.Frame(root, bg="#161B22", height=28)
status_bar.pack(fill=tk.X, side=tk.BOTTOM)
tk.Frame(status_bar, bg="#21262D", height=1).pack(fill=tk.X)
status_var = tk.StringVar(value="Ready — load a dataset to begin")
tk.Label(
    status_bar, textvariable=status_var,
    font=("Consolas", 9), bg="#161B22", fg="#8B949E",
    anchor="w", padx=12, pady=4,
).pack(side=tk.LEFT)

# ---------- START ----------
root.mainloop()