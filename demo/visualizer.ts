/**
 * flash-attention-wgsl: Interactive Online-Softmax Visualizer
 * Drives tile state directly from real scaled dot-product logits on seeded Q, K tensors.
 */

import {
  createRandomTensor4D,
  naiveAttention,
  flashAttentionCPU,
  maxAbsoluteError,
  estimateMemoryScaling,
  tensorGet
} from '../src';

interface TileState {
  tr: number;
  tc: number;
  isCausalSkipped: boolean;
  mBlock: number;
  mPrev: number;
  mNew: number;
  alpha: number;
  lPrev: number;
  lNew: number;
}

const GRID_BLOCKS = 6;
const BLOCK_SIZE = 4;
const SEQ_LEN = GRID_BLOCKS * BLOCK_SIZE; // 24
const HEAD_DIM = 16;

class VisualizerApp {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private currentStep = 0;
  private steps: TileState[] = [];
  private isAutoPlaying = false;
  private playTimer: number | null = null;
  private gridGeometry = { offsetX: 0, offsetY: 0, cellSize: 0 };

  constructor() {
    this.canvas = document.getElementById('tile-canvas') as HTMLCanvasElement;
    this.ctx = this.canvas.getContext('2d')!;

    this.computeRealTileStates();
    this.setupListeners();
    this.render();
    this.renderMemoryChart();
    this.probeWebGPU();
  }

  /**
   * Computes exact per-row online softmax recurrences from seeded Q, K tensors.
   * Row accumulators (m, l) reset at the start of every query block tr.
   */
  private computeRealTileStates() {
    const Q = createRandomTensor4D(1, 1, SEQ_LEN, HEAD_DIM, 7);
    const K = createRandomTensor4D(1, 1, SEQ_LEN, HEAD_DIM, 19);
    const scale = 1 / Math.sqrt(HEAD_DIM);

    this.steps = [];

    for (let tr = 0; tr < GRID_BLOCKS; tr++) {
      // Track representative first row of query block tr with true row-level reset
      const qRow = tr * BLOCK_SIZE;
      let runningM = -Infinity;
      let runningL = 0;

      for (let tc = 0; tc < GRID_BLOCKS; tc++) {
        const isCausalSkipped = tc > tr;

        if (isCausalSkipped) {
          this.steps.push({
            tr,
            tc,
            isCausalSkipped: true,
            mBlock: NaN,
            mPrev: runningM,
            mNew: runningM,
            alpha: NaN,
            lPrev: runningL,
            lNew: runningL
          });
          continue;
        }

        // Compute real scaled dot-product logits for query row against key block tc
        const logits: number[] = [];
        let mBlock = -Infinity;
        for (let j = 0; j < BLOCK_SIZE; j++) {
          const kCol = tc * BLOCK_SIZE + j;
          if (kCol > qRow) {
            logits.push(-Infinity);
            continue;
          }
          let dot = 0;
          for (let d = 0; d < HEAD_DIM; d++) {
            dot += tensorGet(Q, 0, 0, qRow, d) * tensorGet(K, 0, 0, kCol, d);
          }
          const s = dot * scale;
          logits.push(s);
          if (s > mBlock) mBlock = s;
        }

        const mPrev = runningM;
        const lPrev = runningL;
        const mNew = Math.max(mPrev, mBlock);
        const alpha = Number.isFinite(mPrev) ? Math.exp(mPrev - mNew) : 0;

        let blockSum = 0;
        for (const s of logits) {
          if (Number.isFinite(s)) {
            blockSum += Math.exp(s - mNew);
          }
        }
        const lNew = alpha * lPrev + blockSum;

        runningM = mNew;
        runningL = lNew;

        this.steps.push({
          tr,
          tc,
          isCausalSkipped: false,
          mBlock,
          mPrev,
          mNew,
          alpha,
          lPrev,
          lNew
        });
      }
    }
  }

  private setupListeners() {
    document.getElementById('next-step-btn')?.addEventListener('click', () => this.stepBy(1));
    document.getElementById('prev-step-btn')?.addEventListener('click', () => this.stepBy(-1));
    document.getElementById('reset-btn')?.addEventListener('click', () => {
      this.stopAutoPlay();
      this.currentStep = 0;
      this.render();
    });
    document.getElementById('auto-play-btn')?.addEventListener('click', () => this.toggleAutoPlay());
    document.getElementById('run-verify-btn')?.addEventListener('click', () => this.runParityCheck());

    this.canvas.addEventListener('click', (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const { offsetX, offsetY, cellSize } = this.gridGeometry;
      const c = Math.floor((x - offsetX) / cellSize);
      const r = Math.floor((y - offsetY) / cellSize);
      if (r >= 0 && r < GRID_BLOCKS && c >= 0 && c < GRID_BLOCKS) {
        this.stopAutoPlay();
        this.currentStep = r * GRID_BLOCKS + c;
        this.render();
      }
    });

    window.addEventListener('keydown', (ev) => {
      if (ev.target instanceof HTMLButtonElement) return;
      if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        this.stepBy(1);
      } else if (ev.key === 'ArrowLeft') {
        ev.preventDefault();
        this.stepBy(-1);
      } else if (ev.key === ' ') {
        ev.preventDefault();
        this.toggleAutoPlay();
      } else if (ev.key === 'r' || ev.key === 'R') {
        this.stopAutoPlay();
        this.currentStep = 0;
        this.render();
      }
    });

    window.addEventListener('resize', () => this.render());
  }

  private stepBy(delta: number) {
    this.currentStep = (this.currentStep + delta + this.steps.length) % this.steps.length;
    this.render();
  }

  private toggleAutoPlay() {
    if (this.isAutoPlaying) {
      this.stopAutoPlay();
      return;
    }
    this.isAutoPlaying = true;
    const btn = document.getElementById('auto-play-btn');
    if (btn) btn.textContent = 'Pause';
    this.playTimer = window.setInterval(() => this.stepBy(1), 420);
  }

  private stopAutoPlay() {
    this.isAutoPlaying = false;
    const btn = document.getElementById('auto-play-btn');
    if (btn) btn.textContent = 'Play';
    if (this.playTimer !== null) {
      window.clearInterval(this.playTimer);
      this.playTimer = null;
    }
  }

  private render() {
    const { ctx, canvas } = this;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const cssSize = Math.min(396, canvas.parentElement?.clientWidth || 396);
    if (canvas.width !== Math.round(cssSize * dpr) || canvas.height !== Math.round(cssSize * dpr)) {
      canvas.width = Math.round(cssSize * dpr);
      canvas.height = Math.round(cssSize * dpr);
      canvas.style.width = `${cssSize}px`;
      canvas.style.height = `${cssSize}px`;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssSize, cssSize);

    const pad = 24;
    const gap = 4;
    const cellSize = (cssSize - pad * 2) / GRID_BLOCKS;
    this.gridGeometry = { offsetX: pad, offsetY: pad, cellSize };

    const step = this.steps[this.currentStep];

    // Axis labels
    ctx.fillStyle = '#6e6e73';
    ctx.font = '11px ui-monospace, SF Mono, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < GRID_BLOCKS; i++) {
      ctx.fillText(`K${i}`, pad + i * cellSize + cellSize / 2, 11);
      ctx.fillText(`Q${i}`, 11, pad + i * cellSize + cellSize / 2);
    }

    for (let r = 0; r < GRID_BLOCKS; r++) {
      for (let c = 0; c < GRID_BLOCKS; c++) {
        const x = pad + c * cellSize + gap / 2;
        const y = pad + r * cellSize + gap / 2;
        const s = cellSize - gap;
        const isUpper = c > r;
        const isCurrent = r === step.tr && c === step.tc;
        const isSameRowPast = r === step.tr && c < step.tc;
        const isPastRow = r < step.tr;

        ctx.beginPath();
        ctx.roundRect(x, y, s, s, 6);

        if (isCurrent) {
          ctx.fillStyle = isUpper ? '#2c2c32' : '#0a84ff';
          ctx.fill();
          ctx.strokeStyle = isUpper ? 'rgba(255,255,255,0.45)' : '#f5f5f7';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        } else if (isUpper) {
          ctx.fillStyle = '#141418';
          ctx.fill();
          ctx.strokeStyle = 'rgba(255,255,255,0.04)';
          ctx.lineWidth = 1;
          ctx.stroke();
        } else if (isSameRowPast) {
          ctx.fillStyle = 'rgba(10, 132, 255, 0.24)';
          ctx.fill();
          ctx.strokeStyle = 'rgba(10, 132, 255, 0.45)';
          ctx.lineWidth = 1;
          ctx.stroke();
        } else if (isPastRow) {
          ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
          ctx.fill();
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
          ctx.lineWidth = 1;
          ctx.stroke();
        } else {
          ctx.fillStyle = '#19191e';
          ctx.fill();
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
          ctx.lineWidth = 1;
          ctx.stroke();
        }

        if (isUpper) {
          ctx.fillStyle = isCurrent ? '#d1d1d6' : '#48484f';
          ctx.font = '10px ui-monospace, SF Mono, Menlo, monospace';
          ctx.fillText('—', x + s / 2, y + s / 2);
        } else if (isCurrent) {
          ctx.fillStyle = '#ffffff';
          ctx.font = '600 10px ui-monospace, SF Mono, Menlo, monospace';
          ctx.fillText('SRAM', x + s / 2, y + s / 2);
        }
      }
    }

    ctx.restore();

    const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(4) : v < 0 ? '-∞' : '—');
    document.getElementById('step-counter')!.textContent = `${this.currentStep + 1} / ${this.steps.length}`;
    document.getElementById('active-tile')!.textContent = `Q=${step.tr} · K/V=${step.tc}`;

    const statusEl = document.getElementById('tile-status')!;
    statusEl.textContent = step.isCausalSkipped ? 'Skipped (causal mask)' : 'Active (SRAM tile)';
    statusEl.className = step.isCausalSkipped ? 'mono status-skip' : 'mono status-active';

    document.getElementById('state-m-block')!.textContent = step.isCausalSkipped ? '—' : fmt(step.mBlock);
    document.getElementById('state-m-prev')!.textContent = step.isCausalSkipped ? '—' : fmt(step.mPrev);
    document.getElementById('state-m')!.textContent = step.isCausalSkipped ? '—' : fmt(step.mNew);
    document.getElementById('state-alpha')!.textContent = step.isCausalSkipped ? '—' : fmt(step.alpha);
    document.getElementById('state-l')!.textContent = step.isCausalSkipped
      ? '—'
      : `${fmt(step.lPrev)} → ${fmt(step.lNew)}`;
  }

  private renderMemoryChart() {
    const points = estimateMemoryScaling(1, 16, 64, [512, 1024, 2048, 4096, 8192]);
    const chartDiv = document.getElementById('memory-chart');
    if (!chartDiv) return;

    chartDiv.innerHTML = '';
    const maxBytes = points[points.length - 1].naiveVramBytes;

    for (const pt of points) {
      const group = document.createElement('div');
      group.className = 'chart-group';

      const naiveH = Math.max(4, (pt.naiveVramBytes / maxBytes) * 140);
      const flashH = Math.max(4, (pt.flashVramBytes / maxBytes) * 140);
      const naiveMb = (pt.naiveVramBytes / (1024 * 1024)).toFixed(0);
      const flashMb = (pt.flashVramBytes / (1024 * 1024)).toFixed(0);

      group.innerHTML = `
        <div class="chart-bars">
          <div class="bar bar-naive" style="height:${naiveH}px" title="Naive: ${naiveMb} MB"></div>
          <div class="bar bar-flash" style="height:${flashH}px" title="Flash: ${flashMb} MB"></div>
        </div>
        <div class="chart-label">${pt.seqLen}</div>
      `;
      chartDiv.appendChild(group);
    }
  }

  private async probeWebGPU() {
    const statusEl = document.getElementById('webgpu-status');
    if (!statusEl) return;

    if (typeof navigator !== 'undefined' && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          statusEl.textContent = `WebGPU: ${adapter.info?.architecture || 'available'}`;
          return;
        }
      } catch {
        // Fall through to CPU note
      }
    }
    statusEl.textContent = 'WebGPU unavailable · CPU reference';
  }

  private runParityCheck() {
    const logEl = document.getElementById('gpu-run-log');
    if (!logEl) return;

    const btn = document.getElementById('run-verify-btn') as HTMLButtonElement | null;
    if (btn) btn.disabled = true;
    logEl.textContent = 'Running naive vs. tiled attention…';

    window.requestAnimationFrame(() => {
      try {
        const Q = createRandomTensor4D(1, 4, 128, 32, 42);
        const K = createRandomTensor4D(1, 4, 128, 32, 43);
        const V = createRandomTensor4D(1, 4, 128, 32, 44);
        const cfg = { causal: true, blockSizeR: 32, blockSizeC: 32 };

        const t0 = performance.now();
        const naive = naiveAttention(Q, K, V, cfg);
        const t1 = performance.now();
        const flash = flashAttentionCPU(Q, K, V, cfg);
        const t2 = performance.now();

        const maxErr = maxAbsoluteError(naive.output.data, flash.output.data);
        const pass = Number.isFinite(maxErr) && maxErr < 1e-5;

        logEl.textContent = [
          `Status          : ${pass ? 'PASS' : 'CHECK'}`,
          `Max abs error   : ${maxErr.toExponential(2)}`,
          `Naive (CPU)     : ${(t1 - t0).toFixed(2)} ms`,
          `Flash (CPU)     : ${(t2 - t1).toFixed(2)} ms`,
          `Blocks executed : ${flash.tilingMetrics.executedBlocks}`,
          `Causal skipped  : ${flash.tilingMetrics.skippedCausalBlocks}`
        ].join('\n');
      } finally {
        if (btn) btn.disabled = false;
      }
    });
  }
}

window.addEventListener('DOMContentLoaded', () => {
  new VisualizerApp();
});
