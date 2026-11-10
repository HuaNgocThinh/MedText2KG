'use client';

import React from 'react';
import { ProtectedRoute } from '@/components/layout/ProtectedRoute';
import { NavigationHeader } from '@/components/layout/NavigationHeader';
import { Sidebar } from '@/components/layout/Sidebar';

export default function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <ProtectedRoute>
      <a
        href="#main-content"
        className="skip-link sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:px-4 focus:py-2 focus:bg-sky-700 focus:text-white focus:rounded-lg focus:shadow-xl font-medium text-xs"
      >
        Skip to main content
      </a>
      <div className="flex flex-col h-screen w-full max-w-full bg-slate-950 text-slate-100 overflow-x-hidden">
        <NavigationHeader />
        <div className="flex flex-1 overflow-hidden w-full max-w-full min-w-0">
          <Sidebar />
          <main id="main-content" tabIndex={-1} className="flex-1 overflow-y-auto overflow-x-hidden p-6 bg-slate-950 focus:outline-none min-w-0 max-w-full">
            {children}
          </main>
        </div>
      </div>
    </ProtectedRoute>
  );
}

