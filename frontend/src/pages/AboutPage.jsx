import { Link } from 'react-router-dom';
import useDocumentTitle from '../hooks/useDocumentTitle';
import BenchmarkTable from '../components/BenchmarkTable';

export default function AboutPage() {
  useDocumentTitle('About | SAR Classifier');

  const jumpLinks = [
    { href: '#challenge', label: 'Physical challenge' },
    { href: '#pipeline', label: 'Radar pipeline' },
    { href: '#dataset', label: 'Benchmark dataset' },
    { href: '#models', label: 'Dual architectures' },
    { href: '#benchmarks', label: 'Verified benchmarks' },
    { href: '#explainability', label: 'Spatial explainability' },
    { href: '#disclosures', label: 'Limitations' },
    { href: '#datanotice', label: 'Data notice' },
  ];

  return (
    <div className="max-w-5xl mx-auto space-y-16 py-6 md:py-10">
      {/* ── Page Header ── */}
      <header className="space-y-6 border-b border-rule pb-8">
        <h1 className="text-ink">
          Technical specification and radar physics.
        </h1>
        <p className="lead">
          Documentation for the Sentinel-1 C-band ship and iceberg recognition system covering microwave scattering ambiguity, Lee speckle filtering, v1/v2/v3 model design, and operational boundaries.
        </p>

        {/* Anchor Navigation */}
        <nav aria-label="Document sections" className="flex flex-wrap items-center gap-2 pt-2">
          {jumpLinks.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="text-sm px-3 py-1.5 rounded-pill bg-paper-2 border border-rule text-ink-2 hover:text-ink hover:border-rule-2 transition-colors duration-micro"
            >
              {item.label}
            </a>
          ))}
        </nav>
      </header>

      {/* ── 01. The Physical Challenge ── */}
      <section id="challenge" className="space-y-4 scroll-mt-24">
        <h2 className="text-ink">
          Distinguishing vessels from ice in synthetic aperture radar
        </h2>
        <div className="text-ink-2 text-base leading-relaxed space-y-4 max-w-[68ch]">
          <p>
            Maritime domain awareness in sub-polar corridors is constrained by weather. Optical and infrared satellite sensors cannot penetrate persistent cloud cover, advection fog, or the months of polar darkness in high-latitude winter. Spaceborne C-band Synthetic Aperture Radar (SAR) transmits microwave pulses at 5.405 GHz that penetrate atmospheric interference day and night.
          </p>
          <p>
            Interpreting SAR radar imagery carries physical ambiguity. Ships are rigid metallic structures that produce sharp dihedral and trihedral corner-reflector scattering, resulting in concentrated, high-intensity double-bounce returns. Glacial icebergs, composed of compacted freshwater ice, produce intense volumetric scattering from internal crystalline facets and air bubbles that can match the backscatter amplitude of ships. Turbulent sea-surface clutter and varying satellite incidence angles shift surface reflectivity, making fixed thresholding unreliable.
          </p>
        </div>
      </section>

      {/* ── 02. Processing Pipeline ── */}
      <section id="pipeline" className="border-t border-rule pt-12 space-y-6 scroll-mt-24">
        <div className="space-y-2">
          <h2 className="text-ink">
            Four-stage radar transformation pipeline
          </h2>
          <p className="text-ink-2 text-base max-w-[65ch]">
            Every ingested radar chip passes through four sequential operations designed to attenuate sea clutter without blurring metallic deck signatures.
          </p>
        </div>

        <ol className="console-panels grid-cols-1 md:grid-cols-2 list-none p-0 m-0">
          <li className="p-6 space-y-2">
            <div className="flex items-baseline justify-between">
              <h3 className="text-ink">Raw polarimetric ingestion</h3>
              <span className="num text-sm text-cool">Stage 1</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              Reads dual-polarization C-band matrices (<code className="font-mono text-cool">HH</code> co-pol and <code className="font-mono text-cool">HV</code> cross-pol in dB) from Sentinel-1 IW GRDH products alongside satellite look angle <code className="font-mono text-cool">θ</code>.
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              75 × 75 grid (5,625 px per band)
            </div>
          </li>

          <li className="p-6 space-y-2">
            <div className="flex items-baseline justify-between">
              <h3 className="text-ink">Adaptive Lee speckle filter</h3>
              <span className="num text-sm text-cool">Stage 2</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              A 5 × 5 spatial Lee filter suppresses multiplicative speckle noise over homogeneous sea surfaces while preserving sharp metallic scattering edges using global raw image variance.
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              5 × 5 window with edge preservation
            </div>
          </li>

          <li className="p-6 space-y-2">
            <div className="flex items-baseline justify-between">
              <h3 className="text-ink">Multi-model inference</h3>
              <span className="num text-sm text-cool">Stage 3</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              Feeds unfiltered raw dB, Lee-filtered <code className="font-mono text-cool">[HH, HV, HH − HV]</code>, and a 58-feature vector into the default Fast 4-Model stack (v3-lite), 6-model Hybrid Ensemble (v3), Lee Ensemble (v2), or ResNet50 fusion (v1).
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              ONNX ensembles and classical baseline
            </div>
          </li>

          <li className="p-6 space-y-2">
            <div className="flex items-baseline justify-between">
              <h3 className="text-ink">Explainability and conformal triage</h3>
              <span className="num text-sm text-accent">Stage 4</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              Outputs class probabilities, Target-to-Clutter Ratio (dB), Equivalent Number of Looks (ENL), TF-free ConvNeXt Eigen-CAM + XGBoost TreeSHAP attributions (plus optional v1 Grad-CAM), Mondrian conformal label sets, and selective human review gates.
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              Review gate 0.87 (v3-lite) · 0.84 (v3) · 0.825 (v2)
            </div>
          </li>
        </ol>
      </section>

      {/* ── 03. Benchmark Dataset ── */}
      <section id="dataset" className="border-t border-rule pt-12 space-y-6 scroll-mt-24">
        <div className="space-y-2">
          <h2 className="text-ink">
            Statoil and C-CORE benchmark dataset
          </h2>
          <p className="text-ink-2 text-base max-w-[65ch]">
            Models were developed using radar chips from the Kaggle Statoil/C-CORE Iceberg Classifier Challenge, acquired by the European Space Agency Sentinel-1 constellation in C-band (5.405 GHz) Interferometric Wide (IW) swath mode.
          </p>
        </div>

        <dl className="console-panels grid-cols-2 lg:grid-cols-4">
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">Sample count</dt>
            <dd className="num text-2xl font-medium text-ink">1,604</dd>
            <dd className="text-sm text-muted">Labeled radar chips</dd>
          </div>
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">Polarization</dt>
            <dd className="num text-2xl font-medium text-cool">HH + HV</dd>
            <dd className="text-sm text-muted">Co-pol and cross-pol dB</dd>
          </div>
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">Chip dimensions</dt>
            <dd className="num text-2xl font-medium text-ink">75 × 75 px</dd>
            <dd className="text-sm text-muted">Nominal 10 m/px spacing</dd>
          </div>
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">Incidence angle</dt>
            <dd className="num text-2xl font-medium text-accent">30° to 46°</dd>
            <dd className="text-sm text-muted">Imputed median 39.5°</dd>
          </div>
        </dl>
      </section>

      {/* ── 04. Model Architectures ── */}
      <section id="models" className="border-t border-rule pt-12 space-y-6 scroll-mt-24">
        <div className="space-y-2">
          <h2 className="text-ink">
            Fast 4-Model (v3-lite), Hybrid (v3), Ensemble (v2), and ResNet50 (v1)
          </h2>
          <p className="text-ink-2 text-base max-w-[65ch]">
            Production serving defaults to Fast 4-Model (v3-lite) for lightweight 512 MB execution, alongside selectable Hybrid (v3), Lee Ensemble (v2), ResNet50 (v1), and the 58-feature classical XGBoost baseline (plus offline GPU v4 CROMA benchmarks).
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
          <div className="console-panel p-6 space-y-3">
            <div className="flex items-baseline justify-between gap-2 border-b border-rule pb-3">
              <h3 className="text-ink">Fast 4-Model (v3-lite)</h3>
              <span className="badge badge-iceberg">UI Default</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              Angle-free native 4-model ONNX/XGBoost stack combining ConvNeXt-Tiny, DenseNet-121, Small CNN Raw, and 58-feature XGBoost (91.83% CV accuracy). Omits legacy v2 Lee branches, includes Mondrian conformal sets, and routes below 0.87 confidence to review.
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              Input: Raw dB + hybrid power (θ ignored)
            </div>
          </div>

          <div className="console-panel p-6 space-y-3">
            <div className="flex items-baseline justify-between gap-2 border-b border-rule pb-3">
              <h3 className="text-ink">Hybrid Ensemble (v3)</h3>
              <span className="badge border-rule text-ink-2">6-Model Stack</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              Angle-free 6-model meta-learner combining the 4 native v3-lite models plus v2 EfficientNetV2-S and v2 Small CNN via L2 logistic stacking. Ignores <code className="font-mono text-accent">θ</code> and routes predictions below 0.84 confidence to human review.
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              Input: Raw dB + 7x7 Lee (θ ignored)
            </div>
          </div>

          <div className="console-panel p-6 space-y-3">
            <div className="flex items-baseline justify-between gap-2 border-b border-rule pb-3">
              <h3 className="text-ink">Ensemble (v2)</h3>
              <span className="badge border-rule text-ink-2">Review threshold</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              Combines EfficientNetV2-S and a custom Small CNN using 8-view test-time augmentation (TTA) across dihedral flips and rotations. Operates strictly on Lee-filtered image arrays, ignoring <code className="font-mono text-accent">θ</code>, with a 0.825 review gate.
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              Input: [75 × 75 × 3] Lee image (θ ignored)
            </div>
          </div>

          <div className="console-panel p-6 space-y-3">
            <div className="flex items-baseline justify-between gap-2 border-b border-rule pb-3">
              <h3 className="text-ink">ResNet50 fusion (v1)</h3>
              <span className="badge badge-ship">Diagnostic (v1)</span>
            </div>
            <p className="text-sm text-ink-2 leading-relaxed">
              Combines a convolutional ResNet50 backbone over Lee-filtered <code className="font-mono text-cool">[HH, HV, HH − HV]</code> chips with an auxiliary MLP branch encoding satellite incidence angle <code className="font-mono text-cool">θ</code>. Powers angle sensitivity sweeps and XGBoost comparison.
            </p>
            <div className="num text-sm text-muted pt-2 border-t border-rule">
              Input: [75 × 75 × 3] composite + scalar θ
            </div>
          </div>
        </div>

        <div className="console-panel p-6 space-y-2">
          <div className="flex items-baseline justify-between gap-2 flex-wrap">
            <h3 className="text-base font-medium text-ink">GLCM, clutter, and morphology XGBoost (v3)</h3>
            <span className="text-sm text-muted">Comparison baseline &amp; v3 L1 stack vote</span>
          </div>
          <p className="text-sm text-ink-2 leading-relaxed">
            Extracts 58 strictly angle-free physical radar features: 24 rotation-invariant Haralick textures (GLCM d=1, 2) and 24 statistical clutter moments on 5x5 Lee channels, plus 10 raw-dB target morphology and linear-power radiometry features.
          </p>
        </div>
      </section>

      {/* ── 05. Verified Benchmarks ── */}
      <section id="benchmarks" className="border-t border-rule pt-12 space-y-6 scroll-mt-24">
        <div className="space-y-3">
          <h2 className="text-ink">
            Cross-validated performance and human review yield
          </h2>
          <p className="text-ink-2 text-base max-w-[68ch]">
            Evaluated via coarse angle-grouped 5-fold nested cross-validation on Statoil/C-CORE (N=1,604; no independent test set): default Fast 4-Model (v3-lite) achieves 91.83% overall accuracy (0.976 AUC) and accepts 82.9% of chips at 97.29% selective accuracy above the 0.87 threshold; v3 reaches 91.58%, and the offline GPU v4 (CROMA) benchmark reaches 92.14%.
          </p>
        </div>

        <dl className="console-panels grid-cols-2 lg:grid-cols-4">
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">v3-lite CV accuracy</dt>
            <dd className="num text-2xl font-medium text-ink">91.83%</dd>
            <dd className="text-sm text-muted">Angle-grouped 5-fold CV (0.976 AUC)</dd>
          </div>
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">Accepted accuracy</dt>
            <dd className="num text-2xl font-medium text-cool">97.29%</dd>
            <dd className="text-sm text-muted">At 0.87 v3-lite review threshold</dd>
          </div>
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">Automated yield</dt>
            <dd className="num text-2xl font-medium text-accent">82.9%</dd>
            <dd className="text-sm text-muted">Accepted without conformal escalation</dd>
          </div>
          <div className="p-5 space-y-1">
            <dt className="text-sm text-muted">v4 CROMA (Offline GPU)</dt>
            <dd className="num text-2xl font-medium text-ink">92.14%</dd>
            <dd className="text-sm text-muted">LogLoss 0.18899 · ROC-AUC 0.97833</dd>
          </div>
        </dl>

        <BenchmarkTable />
      </section>

      {/* ── 06. Spatial Explainability ── */}
      <section id="explainability" className="border-t border-rule pt-12 space-y-4 scroll-mt-24">
        <h2 className="text-ink">
          Native ONNX Eigen-CAM + TreeSHAP (and optional v1 Grad-CAM)
        </h2>
        <div className="text-ink-2 text-base leading-relaxed space-y-4 max-w-[68ch]">
          <p>
            Default production explainability runs TensorFlow-free via rank-1 SVD Eigen-CAM over ConvNeXt-Tiny&rsquo;s pre-GAP spatial activations paired with exact 58-feature XGBoost TreeSHAP log-odds contributions (<code className="font-mono text-cool">POST /api/predict/explain-v3</code>).
          </p>
          <p>
            On local or full-TensorFlow deployments, the optional legacy v1 Grad-CAM module also inspects <code className="font-mono text-cool">conv3_block4_3_conv</code> to produce a localized 10 × 10 attention map for ResNet50 (excluded from slim cloud builds to stay under 512 MB RAM).
          </p>
        </div>
      </section>

      {/* ── 07. Limitations & Disclosures ── */}
      <section id="disclosures" className="border-t border-rule pt-12 space-y-6 scroll-mt-24">
        <h2 className="text-ink">
          Known constraints and operational boundaries
        </h2>

        <div className="space-y-4">
          <div className="p-5 rounded-card bg-accent-soft border border-rule-2 space-y-1.5">
            <h3 className="text-base font-medium text-accent">
              Incidence angle sweep is a ResNet50 (v1) sensitivity diagnostic
            </h3>
            <p className="text-sm text-ink-2 leading-relaxed">
              The angle sweep simulator in <code className="font-mono text-cool">/app</code> evaluates how the v1 ResNet50 model responds across scalar incidence inputs from 30° to 46° on a fixed radar matrix. It does not synthesize physical backscatter changes under different viewing geometries. Both the v2 and v3 ensembles ignore incidence angle entirely.
            </p>
          </div>

          <div className="p-5 rounded-card bg-paper-2 border border-rule space-y-1.5">
            <h3 className="text-base font-medium text-ink">
              Evaluation dataset boundaries
            </h3>
            <p className="text-sm text-ink-2 leading-relaxed">
              Cross-validated on Statoil/C-CORE (N=1,604; no independent test set): Fast 4-Model (v3-lite) reaches 91.83% overall accuracy (97.29% selective at 82.9% coverage) and Hybrid Ensemble (v3) reaches 91.58% (96.81% selective at 83.9% coverage), while Mondrian conformal sets flag ambiguous contacts for analyst review.
            </p>
          </div>
        </div>
      </section>

      {/* ── 08. Data Notice ── */}
      <section id="datanotice" className="border-t border-rule pt-12 space-y-4 scroll-mt-24">
        <h2 className="text-ink">
          Competition data notice and licensing
        </h2>
        <div className="text-ink-2 text-base leading-relaxed space-y-4 max-w-[68ch]">
          <p>
            <strong className="text-ink font-medium">Portfolio demonstration:</strong> Code and documentation are published for technical and portfolio demonstration.
          </p>
          <p>
            <strong className="text-ink font-medium">Kaggle Statoil/C-CORE dataset rules:</strong> No proprietary competition chips or derived competition extracts are redistributed inside the public repository, Docker images, or deployments. Built-in demo chips provide synthetic/curated inputs matching the schema.
          </p>
          <p>
            <strong className="text-ink font-medium">License scope:</strong> Application licensing applies solely to original code written for SAR Vision and does not confer rights to external satellite data products.
          </p>
        </div>
      </section>

      {/* ── Bottom Actions ── */}
      <div className="border-t border-rule pt-8 flex flex-wrap items-center justify-between gap-4">
        <Link to="/app" className="btn-primary">
          Launch analysis workspace
        </Link>
        <Link to="/" className="btn-quiet">
          Return to overview
        </Link>
      </div>
    </div>
  );
}
