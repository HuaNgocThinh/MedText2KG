'use client';

import React from 'react';
import { ShieldAlert } from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import type { UserRole } from '@/types/auth';

interface RoleGuardProps {
  requiredRoles: readonly UserRole[];
  children: React.ReactNode;
  fallback?: React.ReactNode;
}

export function RoleGuard({ requiredRoles, children, fallback }: RoleGuardProps) {
  const hasRole = useAuthStore((state) => state.hasRole);
  const user = useAuthStore((state) => state.user);

  const isAuthorized = hasRole(...requiredRoles);

  if (isAuthorized) {
    return <>{children}</>;
  }

  if (fallback) {
    return <>{fallback}</>;
  }

  return (
    <div className="p-8 max-w-2xl mx-auto my-12 bg-slate-900 border border-rose-900/40 rounded-xl text-center space-y-4 shadow-xl">
      <div className="w-12 h-12 mx-auto rounded-full bg-rose-500/10 border border-rose-500/20 flex items-center justify-center text-rose-400">
        <ShieldAlert className="w-6 h-6" />
      </div>
      <div>
        <h2 className="text-lg font-semibold text-slate-100">Access Restricted (403 Forbidden)</h2>
        <p className="text-sm text-slate-400 mt-1 max-w-md mx-auto">
          Your current enterprise principal{' '}
          <span className="font-mono text-slate-300 font-semibold">({user?.username || 'Unknown'})</span>{' '}
          with role <span className="font-mono text-amber-400">[{user?.roles?.join(', ')}]</span> lacks
          the required permissions for this subsystem.
        </p>
      </div>

      <div className="bg-slate-950/70 p-3 rounded-lg border border-slate-800 text-xs font-mono text-slate-400 max-w-md mx-auto">
        Required RBAC Role: <span className="text-sky-400">{requiredRoles.join(' or ')}</span>
      </div>

      <p className="text-xs text-slate-400">
        Please contact your hospital system administrator or switch to an authorized identity.
      </p>
    </div>
  );
}

