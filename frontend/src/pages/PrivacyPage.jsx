import { Link } from 'react-router-dom';
import useDocumentTitle from '../hooks/useDocumentTitle';

export default function PrivacyPage() {
  useDocumentTitle('Privacy Policy | SAR Classifier');

  const privacyFacts = [
    {
      id: 'no-cookies',
      title: 'Zero cookies and no third-party trackers',
      description:
        'This application does not use cookies, tracking pixels, session storage identifiers, or external analytics scripts. No advertising SDKs or tracking beacons are loaded, and no cookie consent banner is needed.',
    },
    {
      id: 'self-hosted',
      title: 'Zero third-party requests and self-hosted assets',
      description:
        'All application dependencies, including fonts (Space Grotesk and JetBrains Mono) and interface assets, are self-hosted and delivered directly from the application origin. Your browser initiates zero outbound connections to Google Fonts, public CDNs, or external telemetry services.',
    },
    {
      id: 'history-fields',
      title: 'Stored prediction history fields',
      description:
        'When history is enabled, only structured prediction metadata is recorded: timestamp, predicted class (ship/iceberg), confidence score, probability of iceberg, radar incidence angle (θ, when supplied), pipeline model used, input source route (predict, batch, or upload), and optional analyst review overrides. Raw radar pixel arrays (band_1, band_2) and uploaded filenames are never stored.',
    },
    {
      id: 'in-memory-uploads',
      title: 'In-memory file processing',
      description:
        'Uploaded SAR chips (.json and .npz files) are parsed and evaluated strictly in volatile RAM. Uploaded files and raw radar payloads are never written to disk, scratch directories, or persistent cloud storage.',
    },
    {
      id: 'in-memory-rate-limits',
      title: 'In-memory rate limiting',
      description:
        'Rate limiting for compute-intensive endpoints (such as Grad-CAM heatmap generation) is maintained strictly in server process memory using a sliding token window. Counter states reset automatically upon application or worker restart and are never persisted to databases.',
    },
    {
      id: 'server-logs-and-history',
      title: 'Privacy-preserving logs and deployment visibility',
      description:
        'Server operational logs record HTTP statuses, endpoints, and sanitized format extensions without capturing raw radar imagery or original user file paths. When prediction history is enabled on a shared deployment, recorded inference history is visible across clients of that instance. Operators can fully disable history storage by setting HISTORY_ENABLED=false. The public deployment is hosted on Vercel (frontend static hosting and same-origin /api rewrites) and Render (FastAPI inference backend), and those providers receive standard HTTP request metadata as part of serving traffic.',
    },
  ];

  return (
    <div className="max-w-4xl mx-auto space-y-12 py-6 md:py-10">
      {/* ── Page Header ── */}
      <header className="space-y-4 border-b border-rule pb-8">
        <h1 className="text-ink">
          Privacy and data handling policy.
        </h1>
        <p className="lead">
          SAR Vision runs without third-party trackers, persistent pixel storage, or external font requests. This page states what is processed in memory and what metadata is stored.
        </p>
      </header>

      {/* ── Structured Privacy Disclosures ── */}
      <div className="divide-y divide-rule border-b border-rule">
        {privacyFacts.map((fact) => (
          <section
            key={fact.id}
            id={fact.id}
            className="py-7 grid grid-cols-1 md:grid-cols-12 gap-4 items-baseline"
          >
            <h2 className="md:col-span-5 text-xl font-medium text-ink leading-snug">
              {fact.title}
            </h2>
            <p className="md:col-span-7 text-base text-ink-2 leading-relaxed m-0">
              {fact.description}
            </p>
          </section>
        ))}
      </div>

      {/* ── Return Links ── */}
      <div className="flex flex-wrap items-center justify-between gap-4 pt-2">
        <Link to="/app" className="btn-primary">
          Open analysis workspace
        </Link>
        <Link to="/about" className="btn-quiet">
          Technical specifications
        </Link>
      </div>
    </div>
  );
}
