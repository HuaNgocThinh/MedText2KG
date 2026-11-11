'use client';

import React from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  FileText,
  Network,
  Sparkles,
  Layers,
  AlertTriangle,
  ClipboardList,
  Lock,
} from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import type { UserRole } from '@/types/auth';

interface NavItem {
  label: string;
  href: string;
  icon: React.ComponentType<{ className?: string }>;
  description: string;
  roles?: readonly UserRole[];
}

const NAV_ITEMS: readonly NavItem[] = [
  {
    label: 'Workbench',
    href: '/workbench',
    icon: FileText,
    description: 'Clinical narrative extraction & GraphIR',
  },
  {
    label: 'Graph Explorer',
    href: '/explorer',
    icon: Network,
    description: 'Interactive Neo4j knowledge topology',
  },
  {
    label: 'Clinical GraphRAG',
    href: '/rag',
    icon: Sparkles,
    description: 'Active knowledge assistant & Text2Cypher',
    roles: ['CLINICIAN', 'PHYSICIAN_REVIEWER', 'REVIEWER', 'SYSTEM_ADMIN'],
  },
  {
    label: 'Batch Ingestion',
    href: '/batch',
    icon: Layers,
    description: 'Asynchronous document queue monitor',
  },
  {
    label: 'Quarantine Review',
    href: '/quarantine',
    icon: AlertTriangle,
    description: 'Physician human-in-the-loop queue',
    roles: ['REVIEWER', 'SYSTEM_ADMIN'],
  },
  {
    label: 'Audit Trail',
    href: '/audit',
    icon: ClipboardList,
    description: 'HIPAA & PHI immutable audit explorer',
    roles: ['AUDITOR', 'SYSTEM_ADMIN'],
  },
] as const;

export function Sidebar() {
  const pathname = usePathname();
  const { hasRole, user } = useAuthStore();
  const isAdmin =
    hasRole('SYSTEM_ADMIN') ||
    user?.roles?.includes('SYSTEM_ADMIN') ||
    user?.role === 'SYSTEM_ADMIN';

  return (
    <aside id="sidebar" aria-label="Clinical Subsystems Navigation" className="w-64 bg-slate-900/95 border-r border-slate-800 flex flex-col justify-between p-4 shrink-0">
      <nav className="space-y-1.5">
        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 px-3 py-2">
          Clinical Subsystems
        </div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = pathname === item.href;
          const isPermitted = isAdmin || !item.roles || hasRole(...item.roles);
          const navId = `nav-${item.href.replace('/', '')}`;

          if (!isPermitted) {
            return (
              <div
                key={item.href}
                id={`${navId}-locked`}
                data-testid={`${navId}-locked`}
                aria-disabled="true"
                className="flex items-center justify-between px-3 py-2.5 rounded-lg text-slate-300 bg-slate-900/60 cursor-not-allowed text-sm border border-slate-800/40"
                title={`Requires ${item.roles?.join(' or ')} permission`}
              >
                <div className="flex items-center space-x-3">
                  <Icon className="w-4 h-4 text-slate-400" />
                  <span className="font-medium text-slate-300">{item.label}</span>
                </div>
                <Lock className="w-3.5 h-3.5 text-slate-400" />
              </div>
            );
          }

          return (
            <Link
              key={item.href}
              id={navId}
              data-testid={navId}
              href={item.href}
              className={`flex items-center space-x-3 px-3 py-2.5 rounded-lg text-sm font-medium transition ${
                isActive
                  ? 'bg-sky-500/15 text-sky-400 border border-sky-500/30'
                  : 'text-slate-300 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent'
              }`}
            >
              <Icon className={`w-4 h-4 ${isActive ? 'text-sky-400' : 'text-slate-400'}`} />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </nav>

      {/* Sidebar Minimalist Footer */}
      <div className="pt-3 border-t border-slate-800/60 px-1 flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>R5.2.8-Ent</span>
        <span className="text-slate-400">Tenant Strict</span>
      </div>
    </aside>
  );
}

