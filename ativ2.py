"""
Algoritmo Genetico padrao - descoberta de uma sequencia de numeros secretos.

Estrutura segue o padrao classico:
  1. Inicializacao da populacao
  2. Avaliacao (funcao de aptidao / fitness)
  3. Selecao dos mais aptos (torneio)
  4. Reproducao (crossover + mutacao)
  5. Atualizacao da populacao (com elitismo)
  6. Iteracao ate atingir criterio de parada

Bibliotecas necessarias:
    pip install matplotlib
"""

import tkinter as tk
from tkinter import scrolledtext, messagebox
import random
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ====== PARAMETROS DO AG ======
TAMANHO_ALVO = 10            # quantos numeros formam a sequencia secreta
TAMANHO_POPULACAO = 30       # individuos por geracao
TAMANHO_TORNEIO = 3          # tamanho do torneio na selecao
TAXA_CRUZAMENTO = 0.9        # chance de aplicar crossover (vs copia do pai)
TAXA_MUTACAO = 0.10          # chance de cada gene sofrer mutacao
TAMANHO_ELITE = 2            # melhores individuos preservados a cada geracao
VELOCIDADE_PADRAO = 200      # ms entre geracoes no modo automatico

VALOR_MIN_PADRAO = 1
VALOR_MAX_PADRAO = 100


class AlgoritmoGenetico:
    """AG generacional com elitismo para descobrir TAMANHO_ALVO numeros secretos."""

    def __init__(self, valor_min=VALOR_MIN_PADRAO, valor_max=VALOR_MAX_PADRAO, seed=None):
        self.valor_min = valor_min
        self.valor_max = valor_max
        if seed is not None:
            random.seed(seed)

        # O sistema sorteia o alvo secreto que o AG precisa descobrir
        self.alvo = sorted(random.sample(range(valor_min, valor_max + 1), TAMANHO_ALVO))
        self.alvo_set = set(self.alvo)

        self.populacao = []
        self.fitnesses = []
        self.geracao = 0
        self.historico_melhor = []
        self.historico_media = []
        self.geracao_solucao = None

        self._inicializar_populacao()

    # ---------- 1. Inicializacao ----------
    def _gerar_individuo(self):
        """Cria um individuo aleatorio (TAMANHO_ALVO numeros distintos no intervalo)."""
        return random.sample(range(self.valor_min, self.valor_max + 1), TAMANHO_ALVO)

    def _inicializar_populacao(self):
        self.populacao = [self._gerar_individuo() for _ in range(TAMANHO_POPULACAO)]
        self._avaliar_populacao()

    # ---------- 2. Avaliacao (aptidao / fitness) ----------
    def fitness(self, individuo):
        """Numero de genes que coincidem com o alvo secreto."""
        return sum(1 for g in individuo if g in self.alvo_set)

    def _avaliar_populacao(self):
        self.fitnesses = [self.fitness(ind) for ind in self.populacao]
        self.historico_melhor.append(max(self.fitnesses))
        self.historico_media.append(sum(self.fitnesses) / len(self.fitnesses))

    # ---------- 3. Selecao dos mais aptos ----------
    def selecao_torneio(self):
        """Selecao por torneio: sorteia TAMANHO_TORNEIO competidores e devolve o mais apto."""
        competidores = random.sample(range(TAMANHO_POPULACAO), TAMANHO_TORNEIO)
        vencedor = max(competidores, key=lambda i: self.fitnesses[i])
        return self.populacao[vencedor]

    # ---------- 4. Reproducao (crossover + mutacao) ----------
    def crossover(self, pai, mae):
        """Crossover de ponto unico preservando a unicidade dos genes."""
        if random.random() > TAXA_CRUZAMENTO:
            return list(pai)
        ponto = random.randint(1, TAMANHO_ALVO - 1)
        filho = list(pai[:ponto])
        for g in mae:
            if g not in filho:
                filho.append(g)
            if len(filho) == TAMANHO_ALVO:
                break
        while len(filho) < TAMANHO_ALVO:
            cand = random.randint(self.valor_min, self.valor_max)
            if cand not in filho:
                filho.append(cand)
        return filho

    def mutacao(self, individuo):
        """Cada gene tem TAXA_MUTACAO de chance de ser substituido por outro valor do intervalo."""
        novo = list(individuo)
        for i in range(len(novo)):
            if random.random() < TAXA_MUTACAO:
                while True:
                    cand = random.randint(self.valor_min, self.valor_max)
                    if cand not in novo:
                        novo[i] = cand
                        break
        return novo

    # ---------- 5. Atualizacao da populacao ----------
    def proxima_geracao(self):
        """Executa uma geracao completa: elitismo + selecao + crossover + mutacao."""
        ordenados = sorted(range(TAMANHO_POPULACAO),
                            key=lambda i: self.fitnesses[i], reverse=True)
        nova_pop = [list(self.populacao[i]) for i in ordenados[:TAMANHO_ELITE]]

        while len(nova_pop) < TAMANHO_POPULACAO:
            pai = self.selecao_torneio()
            mae = self.selecao_torneio()
            filho = self.crossover(pai, mae)
            filho = self.mutacao(filho)
            nova_pop.append(filho)

        self.populacao = nova_pop
        self._avaliar_populacao()
        self.geracao += 1

        if self.encontrou_otimo() and self.geracao_solucao is None:
            self.geracao_solucao = self.geracao

    # ---------- 6. Criterio de parada ----------
    def encontrou_otimo(self):
        return max(self.fitnesses) == TAMANHO_ALVO

    def melhor_individuo(self):
        idx = self.fitnesses.index(max(self.fitnesses))
        return self.populacao[idx], self.fitnesses[idx]


class InterfaceGrafica:
    """Interface visual usando Tkinter + Matplotlib."""

    def __init__(self, root):
        self.root = root
        self.root.title("Algoritmo Genetico - Descoberta de Numeros Secretos")
        self.root.configure(bg="#1e1e2e")
        self.root.update_idletasks()
        w = self.root.winfo_screenwidth()
        h = self.root.winfo_screenheight()
        self.root.geometry(f"{min(1400, w)}x{min(900, h)}+0+0")

        self.valor_min = VALOR_MIN_PADRAO
        self.valor_max = VALOR_MAX_PADRAO
        self.ag = AlgoritmoGenetico(self.valor_min, self.valor_max)
        self.auto_rodando = False

        self.piscando = False
        self.piscar_contador = 0
        self.cor_original_root = "#1e1e2e"

        self._criar_widgets()
        self._atualizar_tudo()
        self._log_inicial()

    # ============================================================
    # CONSTRUCAO DA INTERFACE
    # ============================================================
    def _criar_widgets(self):
        # Titulo
        tk.Label(
            self.root,
            text="Algoritmo Genetico - Descoberta de Numeros Secretos",
            font=("Arial", 14, "bold"),
            bg="#1e1e2e", fg="#cdd6f4"
        ).pack(pady=5)

        # Barra de configuracao de intervalo
        frame_config = tk.Frame(self.root, bg="#45475a", height=45)
        frame_config.pack(fill=tk.X, padx=10, pady=(0, 3))

        tk.Label(
            frame_config, text="Intervalo dos numeros:",
            font=("Arial", 10, "bold"), bg="#45475a", fg="#f9e2af"
        ).pack(side=tk.LEFT, padx=(15, 10), pady=8)

        tk.Label(frame_config, text="Min:",
                 font=("Arial", 10), bg="#45475a", fg="#cdd6f4").pack(side=tk.LEFT)
        self.entry_min = tk.Entry(
            frame_config, width=8, font=("Arial", 11),
            bg="#1e1e2e", fg="#cdd6f4", insertbackground="white", justify="center"
        )
        self.entry_min.insert(0, str(VALOR_MIN_PADRAO))
        self.entry_min.pack(side=tk.LEFT, padx=2)

        tk.Label(frame_config, text="Max:",
                 font=("Arial", 10), bg="#45475a", fg="#cdd6f4").pack(side=tk.LEFT, padx=(10, 0))
        self.entry_max = tk.Entry(
            frame_config, width=8, font=("Arial", 11),
            bg="#1e1e2e", fg="#cdd6f4", insertbackground="white", justify="center"
        )
        self.entry_max.insert(0, str(VALOR_MAX_PADRAO))
        self.entry_max.pack(side=tk.LEFT, padx=2)

        tk.Button(
            frame_config, text="Aplicar",
            font=("Arial", 10, "bold"), bg="#fab387", fg="#1e1e2e",
            command=self._aplicar_intervalo,
            cursor="hand2", borderwidth=0, padx=12, pady=4
        ).pack(side=tk.LEFT, padx=15)

        tk.Label(frame_config, text="Presets:",
                 font=("Arial", 10), bg="#45475a", fg="#cdd6f4").pack(side=tk.LEFT, padx=(20, 5))
        for label, vmin, vmax in [("1-50", 1, 50), ("1-100", 1, 100),
                                   ("1-500", 1, 500), ("1-1000", 1, 1000)]:
            tk.Button(
                frame_config, text=label,
                font=("Arial", 9, "bold"), bg="#74c7ec", fg="#1e1e2e",
                command=lambda a=vmin, b=vmax: self._aplicar_preset(a, b),
                cursor="hand2", borderwidth=0, padx=8, pady=2
            ).pack(side=tk.LEFT, padx=3)

        # Frame principal
        frame_principal = tk.Frame(self.root, bg="#1e1e2e")
        frame_principal.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Lado esquerdo: graficos
        frame_esq = tk.Frame(frame_principal, bg="#1e1e2e")
        frame_esq.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(9, 7), facecolor="#1e1e2e")
        self.ax_comp = self.fig.add_subplot(311)
        self.ax_pop = self.fig.add_subplot(312)
        self.ax_evol = self.fig.add_subplot(313)
        self.fig.tight_layout(pad=2.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=frame_esq)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Lado direito: info e log
        frame_dir = tk.Frame(frame_principal, bg="#313244", width=420)
        frame_dir.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        frame_dir.pack_propagate(False)

        self.label_geracao = tk.Label(
            frame_dir, text="Geracao: 0",
            font=("Arial", 14, "bold"), bg="#313244", fg="#f9e2af"
        )
        self.label_geracao.pack(pady=10)

        self.label_melhor = tk.Label(
            frame_dir, text="Melhor fitness: 0 / 10",
            font=("Arial", 12, "bold"), bg="#313244", fg="#a6e3a1"
        )
        self.label_melhor.pack(pady=2)

        self.label_intervalo = tk.Label(
            frame_dir, text=f"Intervalo: {self.valor_min} a {self.valor_max}",
            font=("Arial", 10), bg="#313244", fg="#fab387"
        )
        self.label_intervalo.pack(pady=2)

        tk.Label(frame_dir, text="Log de eventos:",
                 font=("Arial", 11, "bold"),
                 bg="#313244", fg="#cdd6f4").pack(pady=(10, 5))

        self.log = scrolledtext.ScrolledText(
            frame_dir, width=48, height=24,
            font=("Consolas", 9), bg="#1e1e2e", fg="#cdd6f4",
            insertbackground="white"
        )
        self.log.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)

        # Barra de controles
        frame_ctrl = tk.Frame(self.root, bg="#313244", height=70)
        frame_ctrl.pack(fill=tk.X, padx=10, pady=10)

        estilo = {"font": ("Arial", 11, "bold"), "width": 16, "height": 2,
                  "borderwidth": 0, "cursor": "hand2"}

        self.btn_proximo = tk.Button(
            frame_ctrl, text=">> Proxima Geracao",
            bg="#89b4fa", fg="#1e1e2e",
            command=self._proximo_passo, **estilo
        )
        self.btn_proximo.pack(side=tk.LEFT, padx=8, pady=8)

        self.btn_auto = tk.Button(
            frame_ctrl, text="Iniciar Auto",
            bg="#a6e3a1", fg="#1e1e2e",
            command=self._toggle_auto, **estilo
        )
        self.btn_auto.pack(side=tk.LEFT, padx=8, pady=8)

        self.btn_reset = tk.Button(
            frame_ctrl, text="Reiniciar",
            bg="#f38ba8", fg="#1e1e2e",
            command=self._reiniciar, **estilo
        )
        self.btn_reset.pack(side=tk.LEFT, padx=8, pady=8)

        tk.Button(
            frame_ctrl, text="Ver Populacao",
            bg="#cba6f7", fg="#1e1e2e",
            command=self._ver_populacao, **estilo
        ).pack(side=tk.LEFT, padx=8, pady=8)

        tk.Label(frame_ctrl, text="Velocidade (ms):",
                 font=("Arial", 10), bg="#313244", fg="#cdd6f4").pack(side=tk.LEFT, padx=(30, 5))

        self.velocidade = tk.IntVar(value=VELOCIDADE_PADRAO)
        tk.Scale(
            frame_ctrl, from_=15, to=3000, orient=tk.HORIZONTAL,
            variable=self.velocidade, length=200,
            bg="#313244", fg="#cdd6f4", troughcolor="#45475a",
            highlightthickness=0
        ).pack(side=tk.LEFT, padx=5)

    # ============================================================
    # LOG
    # ============================================================
    def _log_msg(self, msg):
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)

    def _log_inicial(self):
        self.log.delete(1.0, tk.END)
        self._log_msg("=== AG Iniciado ===")
        self._log_msg(f"Intervalo: [{self.valor_min}, {self.valor_max}]")
        self._log_msg(f"Populacao: {TAMANHO_POPULACAO} individuos")
        self._log_msg(f"Cada individuo: {TAMANHO_ALVO} numeros distintos")
        self._log_msg(f"Selecao: torneio de {TAMANHO_TORNEIO}")
        self._log_msg(f"Crossover: {int(TAXA_CRUZAMENTO*100)}%  |  Mutacao: {int(TAXA_MUTACAO*100)}%")
        self._log_msg(f"Elitismo: {TAMANHO_ELITE} melhores preservados")
        self._log_msg(f"\nAlvo secreto: {self.ag.alvo}")
        self._log_msg(f"Melhor fitness inicial: {max(self.ag.fitnesses)}/{TAMANHO_ALVO}")
        self._log_msg("\nUse '>> Proxima Geracao' ou 'Iniciar Auto'.\n")

    # ============================================================
    # EXECUCAO DO AG
    # ============================================================
    def _proximo_passo(self, silencioso=False):
        if self.piscando:
            return
        if self.ag.geracao_solucao is not None:
            if not silencioso:
                self._log_msg(">> Alvo ja encontrado. Clique em 'Reiniciar' para nova rodada.")
            return

        antes = max(self.ag.fitnesses)
        self.ag.proxima_geracao()
        depois = max(self.ag.fitnesses)

        if not silencioso:
            melhor_ind, _ = self.ag.melhor_individuo()
            self._log_msg(f"\n--- Geracao {self.ag.geracao} ---")
            self._log_msg(f"Melhor fitness: {depois}/{TAMANHO_ALVO} (antes {antes})")
            self._log_msg(f"Melhor individuo: {sorted(melhor_ind)}")
            self._log_msg(f"Alvo secreto:     {self.ag.alvo}")

        if self.ag.geracao_solucao is not None:
            self._log_msg(f"\n*** ALVO ENCONTRADO NA GERACAO {self.ag.geracao_solucao} ***")
            self._iniciar_animacao_vitoria()

        if not silencioso:
            self._atualizar_tudo()

    def _toggle_auto(self):
        self.auto_rodando = not self.auto_rodando
        if self.auto_rodando:
            self.btn_auto.config(text="Parar Auto", bg="#f38ba8")
            self._executar_auto()
        else:
            self.btn_auto.config(text="Iniciar Auto", bg="#a6e3a1")

    def _executar_auto(self):
        if not self.auto_rodando:
            return
        delay = self.velocidade.get()
        if delay < 100:
            for _ in range(5):
                if not self.auto_rodando or self.piscando:
                    break
                self._proximo_passo(silencioso=True)
            if not self.piscando:
                self._atualizar_tudo()
            self.root.after(max(delay, 15), self._executar_auto)
        else:
            self._proximo_passo()
            self.root.after(delay, self._executar_auto)

    def _reiniciar(self, novo_alvo=True):
        self.auto_rodando = False
        self.piscando = False
        self.piscar_contador = 0
        self.root.configure(bg=self.cor_original_root)
        self.label_geracao.config(bg="#313244", fg="#f9e2af")
        self.btn_auto.config(text="Iniciar Auto", bg="#a6e3a1")
        seed = random.randint(1, 999999) if novo_alvo else 42
        self.ag = AlgoritmoGenetico(self.valor_min, self.valor_max, seed=seed)
        self._log_inicial()
        self._atualizar_tudo()

    # ============================================================
    # CONFIGURACAO DE INTERVALO
    # ============================================================
    def _aplicar_preset(self, vmin, vmax):
        self.entry_min.delete(0, tk.END)
        self.entry_min.insert(0, str(vmin))
        self.entry_max.delete(0, tk.END)
        self.entry_max.insert(0, str(vmax))
        self._aplicar_intervalo()

    def _aplicar_intervalo(self):
        try:
            vmin = int(self.entry_min.get())
            vmax = int(self.entry_max.get())
            if vmin >= vmax:
                messagebox.showerror("Erro", "Min precisa ser menor que Max!")
                return
            if vmax - vmin + 1 < TAMANHO_ALVO:
                messagebox.showerror(
                    "Erro",
                    f"O intervalo precisa ter pelo menos {TAMANHO_ALVO} numeros!"
                )
                return
            self.valor_min = vmin
            self.valor_max = vmax
            self.label_intervalo.config(text=f"Intervalo: {vmin} a {vmax}")
            self._reiniciar(novo_alvo=True)
        except ValueError:
            messagebox.showerror("Erro", "Digite numeros inteiros validos.")

    # ============================================================
    # JANELA DA POPULACAO
    # ============================================================
    def _ver_populacao(self):
        win = tk.Toplevel(self.root)
        win.title(f"Populacao - Geracao {self.ag.geracao}")
        win.configure(bg="#1e1e2e")
        win.geometry("680x540")

        tk.Label(
            win, text=f"Alvo secreto: {self.ag.alvo}",
            font=("Consolas", 12, "bold"),
            bg="#1e1e2e", fg="#f9e2af"
        ).pack(pady=(12, 4))

        tk.Label(
            win,
            text=f"Populacao de {TAMANHO_POPULACAO} individuos (geracao {self.ag.geracao})",
            font=("Arial", 11, "bold"),
            bg="#1e1e2e", fg="#cdd6f4"
        ).pack(pady=(8, 6))

        txt = scrolledtext.ScrolledText(
            win, font=("Consolas", 10),
            bg="#313244", fg="#cdd6f4",
            width=80, height=22
        )
        txt.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 8))

        idx_melhor = self.ag.fitnesses.index(max(self.ag.fitnesses))
        ordenados = sorted(range(TAMANHO_POPULACAO),
                            key=lambda i: self.ag.fitnesses[i], reverse=True)
        for rank, i in enumerate(ordenados):
            ind = sorted(self.ag.populacao[i])
            f = self.ag.fitnesses[i]
            marcador = "  <<< MELHOR" if i == idx_melhor else ""
            txt.insert(tk.END,
                f"#{rank+1:2d}  Ind {i:2d}  | fit {f:2d}/{TAMANHO_ALVO}  | {ind}{marcador}\n")
        txt.config(state="disabled")

        tk.Button(
            win, text="Fechar",
            font=("Arial", 10, "bold"),
            bg="#f38ba8", fg="#1e1e2e",
            command=win.destroy, padx=20, pady=4
        ).pack(pady=(0, 12))

    # ============================================================
    # DESENHO DOS GRAFICOS
    # ============================================================
    def _atualizar_tudo(self):
        self.label_geracao.config(text=f"Geracao: {self.ag.geracao}")
        melhor_fit = max(self.ag.fitnesses)
        self.label_melhor.config(text=f"Melhor fitness: {melhor_fit} / {TAMANHO_ALVO}")
        self._desenhar_comparacao()
        self._desenhar_populacao()
        self._desenhar_evolucao()
        self.canvas.draw()

    def _desenhar_comparacao(self):
        """Grafico 1: alvo secreto x melhor individuo (acertos destacados)."""
        self.ax_comp.clear()
        self.ax_comp.set_facecolor("#1e1e2e")
        melhor_ind, fit = self.ag.melhor_individuo()
        melhor_ord = sorted(melhor_ind)

        # Alvo no eixo y=1, melhor individuo no eixo y=0
        for v in self.ag.alvo:
            self.ax_comp.scatter(v, 1, s=180, marker="*",
                                 c="#f9e2af", edgecolors="#fab387",
                                 linewidths=1.5, zorder=3)
        for v in melhor_ord:
            cor = "#a6e3a1" if v in self.ag.alvo_set else "#f38ba8"
            self.ax_comp.scatter(v, 0, s=120, marker="o",
                                 c=cor, edgecolors="#cdd6f4",
                                 linewidths=1, zorder=3)

        self.ax_comp.set_yticks([0, 1])
        self.ax_comp.set_yticklabels(["Melhor", "Alvo"], color="#cdd6f4")
        self.ax_comp.set_xlim(self.valor_min - 1, self.valor_max + 1)
        self.ax_comp.set_ylim(-0.5, 1.5)
        self.ax_comp.set_title(
            f"Alvo vs Melhor Individuo  (acertos: {fit}/{TAMANHO_ALVO})",
            color="#cdd6f4", fontsize=11, fontweight="bold"
        )
        self.ax_comp.tick_params(colors="#cdd6f4")
        self.ax_comp.grid(True, alpha=0.15, color="#cdd6f4")
        for spine in self.ax_comp.spines.values():
            spine.set_color("#cdd6f4")

    def _desenhar_populacao(self):
        """Grafico 2: distribuicao de fitness na populacao atual."""
        self.ax_pop.clear()
        self.ax_pop.set_facecolor("#1e1e2e")
        fits_ord = sorted(self.ag.fitnesses, reverse=True)
        cores = []
        for f in fits_ord:
            if f == TAMANHO_ALVO:
                cores.append("#a6e3a1")
            elif f >= TAMANHO_ALVO * 0.7:
                cores.append("#94e2d5")
            elif f >= TAMANHO_ALVO * 0.4:
                cores.append("#f9e2af")
            else:
                cores.append("#f38ba8")
        self.ax_pop.bar(range(TAMANHO_POPULACAO), fits_ord,
                         color=cores, edgecolor="#cdd6f4", linewidth=0.5)
        self.ax_pop.set_title(
            f"Fitness da Populacao  (max: {max(fits_ord)}, media: {sum(fits_ord)/len(fits_ord):.1f})",
            color="#cdd6f4", fontsize=11, fontweight="bold"
        )
        self.ax_pop.set_xlabel("Individuos (ordenados)", color="#cdd6f4", fontsize=9)
        self.ax_pop.set_ylabel("Fitness", color="#cdd6f4", fontsize=9)
        self.ax_pop.set_ylim(0, TAMANHO_ALVO + 0.5)
        self.ax_pop.tick_params(colors="#cdd6f4")
        for spine in self.ax_pop.spines.values():
            spine.set_color("#cdd6f4")

    def _desenhar_evolucao(self):
        """Grafico 3: melhor fitness e fitness medio ao longo das geracoes."""
        self.ax_evol.clear()
        self.ax_evol.set_facecolor("#1e1e2e")
        geracoes = list(range(len(self.ag.historico_melhor)))
        self.ax_evol.plot(geracoes, self.ag.historico_melhor,
                          "o-", color="#a6e3a1", linewidth=2, markersize=4,
                          label="Melhor fitness")
        self.ax_evol.plot(geracoes, self.ag.historico_media,
                          "s--", color="#f9e2af", linewidth=1.5, markersize=3,
                          label="Fitness medio")
        self.ax_evol.axhline(y=TAMANHO_ALVO, color="#fab387",
                             linestyle=":", linewidth=1, alpha=0.6, label="Otimo")
        self.ax_evol.set_title("Evolucao do Fitness",
                               color="#cdd6f4", fontsize=11, fontweight="bold")
        self.ax_evol.set_xlabel("Geracao", color="#cdd6f4", fontsize=9)
        self.ax_evol.set_ylabel("Fitness", color="#cdd6f4", fontsize=9)
        self.ax_evol.set_ylim(0, TAMANHO_ALVO + 0.5)
        self.ax_evol.tick_params(colors="#cdd6f4")
        self.ax_evol.grid(True, alpha=0.2, color="#cdd6f4")
        self.ax_evol.legend(facecolor="#313244", edgecolor="#cdd6f4",
                            labelcolor="#cdd6f4", fontsize=8)
        for spine in self.ax_evol.spines.values():
            spine.set_color("#cdd6f4")

    # ============================================================
    # ANIMACAO DE VITORIA
    # ============================================================
    def _iniciar_animacao_vitoria(self):
        if self.auto_rodando:
            self.auto_rodando = False
            self.btn_auto.config(text="Iniciar Auto", bg="#a6e3a1")
        self.piscando = True
        self.piscar_contador = 0
        self._animar_piscar()
        self.root.after(2500, self._popup_vitoria)

    def _animar_piscar(self):
        if not self.piscando or self.piscar_contador >= 16:
            self.root.configure(bg=self.cor_original_root)
            self.label_geracao.config(bg="#313244", fg="#f9e2af")
            self.piscando = False
            self._atualizar_tudo()
            return
        cores = ["#f9e2af", "#a6e3a1", "#89b4fa", "#f38ba8",
                 "#cba6f7", "#fab387", "#94e2d5", "#f5c2e7"]
        cor = cores[self.piscar_contador % len(cores)]
        self.root.configure(bg=cor)
        self.label_geracao.config(
            bg=cor, fg="#1e1e2e",
            text=f">>> ENCONTROU NA GERACAO {self.ag.geracao_solucao}! <<<"
        )
        self.piscar_contador += 1
        self.root.after(200, self._animar_piscar)

    def _popup_vitoria(self):
        melhor, _ = self.ag.melhor_individuo()
        messagebox.showinfo(
            "VITORIA!",
            f"O AG descobriu o alvo secreto!\n\n"
            f"Geracao: {self.ag.geracao_solucao}\n"
            f"Alvo:    {self.ag.alvo}\n"
            f"Achado:  {sorted(melhor)}"
        )


def main():
    root = tk.Tk()
    InterfaceGrafica(root)
    root.mainloop()


if __name__ == "__main__":
    main()
