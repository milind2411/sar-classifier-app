import { Link } from 'react-router-dom';
import useDocumentTitle from '../hooks/useDocumentTitle';

export default function NotFoundPage() {
  useDocumentTitle('Page not found | SAR Classifier');

  return (
    <div className="flex flex-col items-center justify-center min-h-[55vh] text-center py-12">
      <div className="console-panel p-8 md:p-10 max-w-md space-y-5">
        <span className="num text-4xl font-medium text-accent block">404</span>
        <h1 className="text-2xl font-medium text-ink mx-auto">Page not found</h1>
        <p className="text-muted text-base">
          The requested path does not exist in the SAR Vision workstation.
        </p>
        <div className="pt-2 flex flex-col sm:flex-row items-center justify-center gap-3">
          <Link to="/app" className="btn-primary">
            Return to analysis workspace
          </Link>
          <Link to="/" className="btn-quiet">
            Overview home
          </Link>
        </div>
      </div>
    </div>
  );
}
