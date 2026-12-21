import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Eye, ArrowLeft, LogOut, RefreshCw, Shield } from 'lucide-react';
import './App.css';
import LandingPage from './components/LandingPage';
import LoginPage from './components/LoginPage';
import ProjectList from './components/ProjectList';
import AnnotationWorkspace from './components/AnnotationWorkspace';
import JobsPanel from './components/JobsPanel';
import AdminPanel from './components/AdminPanel';
import logoImg from './logo.png';

import { API_URL } from './config';

// ── Login is kept in an httpOnly cookie (VAPT) ───────────────────
// The browser sends the cookie by itself. JavaScript cannot read it, so no
// token is stored in localStorage / sessionStorage any more.
axios.defaults.withCredentials = true;
// The server needs this header on POST/PUT/DELETE (protection against CSRF)
axios.defaults.headers.common['X-Requested-With'] = 'XMLHttpRequest';

// Remove the token that older versions saved in the browser
localStorage.removeItem('auth_token');
localStorage.removeItem('auth_user');

// true while a user is logged in (so a late 401 from a request that started
// before login cannot throw the new session out)
let isLoggedIn = false;

// ── Auto-logout on 401 from any request ──────────────────────────
axios.interceptors.response.use(
    res => res,
    err => {
        const url = err.config?.url || '';
        const isAuthCall = url.includes('/auth/login') || url.includes('/auth/register') || url.includes('/auth/me');
        if (err.response?.status === 401 && isLoggedIn && !isAuthCall) {
            isLoggedIn = false;
            delete axios.defaults.headers.common['Authorization'];
            window.dispatchEvent(new Event('auth:logout'));
        }
        return Promise.reject(err);
    }
);

function App() {
    const [view, setView]                 = useState('landing');
    const [loginDefaultTab, setLoginDefaultTab] = useState('login');
    const [currentUser, setCurrentUser]   = useState(null);
    const [currentProject, setCurrentProject] = useState(null);
    const [authChecking, setAuthChecking] = useState(true);
    const [showJobs, setShowJobs]         = useState(false);   // the background Jobs window
    const [showAdmin, setShowAdmin]       = useState(false);   // the Admin page (admins only)

    useEffect(() => {
        // Ask the server who we are. If the backend is down or restarting there is no
        // answer at all - that must NOT log the user out, so we wait and try again.
        // Only a real 401 answer from the server means the token is bad.
        let tries = 0;
        const checkLogin = () => {
            axios.get(`${API_URL}/auth/me`)
                .then(async res => {
                    isLoggedIn = true;
                    setCurrentUser(res.data);
                    setView('dashboard');
                    const savedId = sessionStorage.getItem('current_project_id');
                    if (savedId) {
                        try {
                            const projRes = await axios.get(`${API_URL}/projects/${savedId}`);
                            setCurrentProject(projRes.data);
                        } catch {
                            sessionStorage.removeItem('current_project_id');
                        }
                    }
                    setAuthChecking(false);
                })
                .catch(err => {
                    if (err.response?.status === 401) {
                        // not logged in (no cookie, or it expired) -> show the landing page
                        delete axios.defaults.headers.common['Authorization'];
                        setAuthChecking(false);
                    } else if (tries < 20) {
                        // backend not reachable (restarting?) -> keep the token, retry in 3s
                        tries += 1;
                        setTimeout(checkLogin, 3000);
                    } else {
                        // gave up waiting (about 1 minute); token is kept for the next refresh
                        setAuthChecking(false);
                    }
                });
        };
        checkLogin();
    }, []);

    useEffect(() => {
        const handler = () => {
            sessionStorage.removeItem('current_project_id');
            setCurrentUser(null);
            setCurrentProject(null);
            setView('landing');
        };
        window.addEventListener('auth:logout', handler);
        return () => window.removeEventListener('auth:logout', handler);
    }, []);

    const handleLoginSuccess = (user) => {
        isLoggedIn = true;
        setCurrentUser(user);
        setCurrentProject(null);
        setView('dashboard');
    };

    const handleLogout = () => {
        isLoggedIn = false;
        setShowAdmin(false);
        axios.post(`${API_URL}/auth/logout`).catch(() => {});   // server clears the cookie
        sessionStorage.removeItem('current_project_id');
        delete axios.defaults.headers.common['Authorization'];
        setCurrentUser(null);
        setCurrentProject(null);
        setView('landing');
    };

    const handleProjectSelect = (project) => {
        sessionStorage.setItem('current_project_id', project.id);
        setCurrentProject(project);
    };

    const handleBackToDashboard = () => {
        sessionStorage.removeItem('current_project_id');
        setCurrentProject(null);
    };

    const handleProjectUpdated = (updated) => {
        sessionStorage.setItem('current_project_id', updated.id);
        setCurrentProject(updated);
    };

    if (authChecking) {
        return (
            <div className="app-boot">
                <span className="app-boot-icon">
                    <Eye size={40} />
                </span>
            </div>
        );
    }

    if (view === 'landing') {
        return (
            <LandingPage
                onLogin={() => { setLoginDefaultTab('login'); setView('login'); }}
                onGetStarted={() => { setLoginDefaultTab('register'); setView('login'); }}
            />
        );
    }

    if (view === 'login') {
        return (
            <LoginPage
                defaultTab={loginDefaultTab}
                onSuccess={handleLoginSuccess}
                onBack={() => setView('landing')}
            />
        );
    }

    return (
        <div className="app">
            <header className="app-header">
                <div className="app-header-inner">
                    <div className="app-logo">
                        <img src={logoImg} alt="Logo" className="app-logo-img" />
                        <span className="app-logo-text">AI Vision Platform</span>
                    </div>

                    {currentProject && (
                        <nav className="app-nav">
                            <button
                                className="btn-back"
                                onClick={handleBackToDashboard}
                            >
                                <ArrowLeft size={14} />
                                Dashboard
                            </button>
                            <span className="app-nav-project">{currentProject.name}</span>
                        </nav>
                    )}

                    <div className="app-user">
                        <span className="app-user-avatar">
                            {currentUser?.name?.[0]?.toUpperCase() || '?'}
                        </span>
                        <span className="app-user-name">{currentUser?.name}</span>
                        {currentUser?.role === 'admin' && (
                            <button className="app-logout-btn" onClick={() => { setShowAdmin(!showAdmin); setCurrentProject(null); }}
                                title="Manage accounts and clean up the server">
                                <Shield size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
                                {showAdmin ? 'Back to projects' : 'Admin'}
                            </button>
                        )}
                        <button className="app-logout-btn" onClick={() => setShowJobs(true)}
                            title="See what the worker is running, and stop a job">
                            <RefreshCw size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
                            Jobs
                        </button>
                        <button className="app-logout-btn" onClick={handleLogout} title="Sign out">
                            <LogOut size={13} style={{ marginRight: 4, verticalAlign: 'middle' }} />
                            Sign Out
                        </button>
                    </div>
                </div>
            </header>

            {showJobs && <JobsPanel onClose={() => setShowJobs(false)} />}

            <main className="app-main">
                {showAdmin && currentUser?.role === 'admin' ? (
                    <AdminPanel currentUser={currentUser} />
                ) : currentProject ? (
                    <AnnotationWorkspace
                        project={currentProject}
                        onProjectUpdated={handleProjectUpdated}
                    />
                ) : (
                    <ProjectList onProjectSelect={handleProjectSelect} user={currentUser} />
                )}
            </main>
        </div>
    );
}

export default App;
