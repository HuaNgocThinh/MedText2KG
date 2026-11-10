import { create } from 'zustand';
import type { AuthenticatedUser, UserRole } from '@/types/auth';

interface AuthState {
  token: string | null;
  user: AuthenticatedUser | null;
  tenantId: string;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (token: string, user: AuthenticatedUser, tenantId?: string) => void;
  logout: () => void;
  setTenant: (tenantId: string) => void;
  setRole: (roleOrToken: string) => void;
  hasRole: (...roles: readonly UserRole[]) => boolean;
  initializeAuth: () => void;
}

const STORAGE_KEY_TOKEN = 'medtext2kg_auth_token';
const STORAGE_KEY_USER = 'medtext2kg_auth_user';
const STORAGE_KEY_TENANT = 'medtext2kg_auth_tenant';
const STORAGE_KEY_LOGGED_OUT = 'medtext2kg_logged_out';

const DEFAULT_DEMO_USER: AuthenticatedUser = {
  user_id: 'usr-physician-02',
  username: 'dr_physician_01',
  email: 'dr.physician01@hospital.org',
  roles: ['PHYSICIAN_REVIEWER', 'REVIEWER'],
  role: 'REVIEWER',
  tenant_id: 'default_tenant',
  is_active: true,
};

export const useAuthStore = create<AuthState>((set, get) => ({
  token: 'test_token_physician',
  user: DEFAULT_DEMO_USER,
  tenantId: 'default_tenant',
  isAuthenticated: true,
  isLoading: false,

  initializeAuth: () => {
    if (typeof window === 'undefined') {
      set({ isLoading: false });
      return;
    }
    try {
      if (localStorage.getItem(STORAGE_KEY_LOGGED_OUT) === 'true') {
        set({
          token: null,
          user: null,
          isAuthenticated: false,
          isLoading: false,
        });
        return;
      }

      const storedToken = localStorage.getItem(STORAGE_KEY_TOKEN);
      const storedUserStr = localStorage.getItem(STORAGE_KEY_USER);
      const storedTenant = localStorage.getItem(STORAGE_KEY_TENANT);

      if (storedToken && storedUserStr) {
        const parsedUser = JSON.parse(storedUserStr) as AuthenticatedUser;
        const tenant = storedTenant || parsedUser.tenant_id || 'tenant_hospital_a';
        parsedUser.tenant_id = tenant;
        set({
          token: storedToken,
          user: parsedUser,
          tenantId: tenant,
          isAuthenticated: true,
          isLoading: false,
        });
        return;
      }

      // Default initial session for immediate workstation readiness
      set({
        token: 'test_token_physician',
        user: DEFAULT_DEMO_USER,
        tenantId: 'default_tenant',
        isAuthenticated: true,
        isLoading: false,
      });
      return;
    } catch {
      // Ignore storage read errors
    }
    set({ isLoading: false });
  },

  login: (token: string, user: AuthenticatedUser, tenantId?: string) => {
    const activeTenant = tenantId || user.tenant_id || 'tenant_hospital_a';
    const userWithTenant: AuthenticatedUser = {
      ...user,
      tenant_id: activeTenant,
    };
    if (typeof window !== 'undefined') {
      try {
        localStorage.removeItem(STORAGE_KEY_LOGGED_OUT);
        localStorage.setItem(STORAGE_KEY_TOKEN, token);
        localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(userWithTenant));
        localStorage.setItem(STORAGE_KEY_TENANT, activeTenant);
      } catch {
        // Ignore storage write errors
      }
    }
    set({
      token,
      user: userWithTenant,
      tenantId: activeTenant,
      isAuthenticated: true,
      isLoading: false,
    });
  },

  logout: () => {
    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem(STORAGE_KEY_LOGGED_OUT, 'true');
        localStorage.removeItem(STORAGE_KEY_TOKEN);
        localStorage.removeItem(STORAGE_KEY_USER);
        localStorage.removeItem(STORAGE_KEY_TENANT);
      } catch {
        // Ignore storage remove errors
      }
    }
    set({
      token: null,
      user: null,
      isAuthenticated: false,
      isLoading: false,
    });
  },

  setTenant: (tenantId: string) => {
    const { user } = get();
    const updatedUser = user ? { ...user, tenant_id: tenantId } : null;
    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem(STORAGE_KEY_TENANT, tenantId);
        if (updatedUser) {
          localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(updatedUser));
        }
      } catch {
        // Ignore storage write errors
      }
    }
    set({
      tenantId,
      user: updatedUser,
    });
  },

  setRole: (roleOrToken: string) => {
    const { user } = get();
    let normalizedRole: UserRole = 'REVIEWER';
    let token = roleOrToken;

    if (roleOrToken === 'test_token_physician' || roleOrToken === 'PHYSICIAN_REVIEWER' || roleOrToken === 'REVIEWER') {
      normalizedRole = 'REVIEWER';
      token = 'test_token_physician';
    } else if (roleOrToken === 'test_token_researcher' || roleOrToken === 'CLINICAL_RESEARCHER' || roleOrToken === 'CLINICIAN') {
      normalizedRole = 'CLINICIAN';
      token = 'test_token_researcher';
    } else if (roleOrToken === 'test_token_admin' || roleOrToken === 'SYSTEM_ADMIN') {
      normalizedRole = 'SYSTEM_ADMIN';
      token = 'test_token_admin';
    } else if (roleOrToken === 'test_token_auditor' || roleOrToken === 'AUDITOR') {
      normalizedRole = 'AUDITOR';
      token = 'test_token_auditor';
    }

    const updatedUser: AuthenticatedUser = user
      ? {
          ...user,
          roles: [normalizedRole],
          role: normalizedRole,
        }
      : {
          user_id: `usr-${normalizedRole.toLowerCase()}`,
          username: `demo_${normalizedRole.toLowerCase()}`,
          email: `${normalizedRole.toLowerCase()}@hospital.org`,
          roles: [normalizedRole],
          role: normalizedRole,
          tenant_id: get().tenantId || 'default_tenant',
          is_active: true,
        };

    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem(STORAGE_KEY_TOKEN, token);
        localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(updatedUser));
      } catch {
        // Ignore storage write errors
      }
    }

    set({
      token,
      user: updatedUser,
    });
  },

  hasRole: (...roles: readonly UserRole[]) => {
    const { user } = get();
    if (!user) {
      return false;
    }

    const assignedRoles: UserRole[] = [];
    if (Array.isArray(user.roles)) {
      assignedRoles.push(...user.roles);
    }
    if (user.role && !assignedRoles.includes(user.role)) {
      assignedRoles.push(user.role);
    }

    if (assignedRoles.length === 0) {
      return false;
    }

    // SYSTEM_ADMIN possesses superuser access across all features
    if (assignedRoles.includes('SYSTEM_ADMIN')) {
      return true;
    }

    return roles.some((targetRole) => {
      if (assignedRoles.includes(targetRole)) {
        return true;
      }
      // Backward compatibility aliases
      if (targetRole === 'CLINICIAN' && assignedRoles.includes('CLINICAL_RESEARCHER')) {
        return true;
      }
      if (targetRole === 'REVIEWER' && assignedRoles.includes('PHYSICIAN_REVIEWER')) {
        return true;
      }
      return false;
    });
  },
}));

