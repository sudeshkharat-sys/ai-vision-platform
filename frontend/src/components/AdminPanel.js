import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { API_URL } from '../config';

// Admin page: all accounts, set passwords, create accounts, and clean up
// folders of projects that were deleted from the screen but are still on the disk.

const box = { background: '#fff', border: '1px solid #e2e2e2', borderRadius: 12, padding: 20, marginBottom: 24 };
const cell = { padding: '8px 10px', textAlign: 'left', borderBottom: '1px solid #eee', fontSize: 13 };
const input = { padding: '8px 10px', border: '1px solid #ccc', borderRadius: 6, fontSize: 13 };

function formatSize(bytes) {
    if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
    if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
    if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
    return `${bytes} B`;
}

function errorText(err) {
    const detail = err.response?.data?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail) && detail[0]?.msg) return detail[0].msg;   // validation error
    return 'Something went wrong.';
}

// ── Accounts ─────────────────────────────────────────────────────
function Accounts({ currentUser }) {
    const [users, setUsers] = useState([]);
    const [message, setMessage] = useState('');
    const [newUser, setNewUser] = useState({ name: '', email: '', password: '', role: 'user' });

    const loadUsers = () => {
        axios.get(`${API_URL}/admin/users`)
            .then(res => setUsers(res.data))
            .catch(err => setMessage(errorText(err)));
    };
    useEffect(loadUsers, []);

    const createUser = async (e) => {
        e.preventDefault();
        setMessage('');
        try {
            await axios.post(`${API_URL}/admin/users`, newUser);
            setNewUser({ name: '', email: '', password: '', role: 'user' });
            setMessage('Account created.');
            loadUsers();
        } catch (err) {
            setMessage(errorText(err));
        }
    };

    const setPassword = async (user) => {
        const password = window.prompt(`New password for ${user.email} (at least 8 characters):`);
        if (!password) return;
        try {
            await axios.put(`${API_URL}/admin/users/${user.id}/password`, { password });
            setMessage(`Password changed for ${user.email}.`);
        } catch (err) {
            setMessage(errorText(err));
        }
    };

    const changeRole = async (user) => {
        const role = user.role === 'admin' ? 'user' : 'admin';
        try {
            await axios.put(`${API_URL}/admin/users/${user.id}/role`, { role });
            loadUsers();
        } catch (err) {
            setMessage(errorText(err));
        }
    };

    const changeActive = async (user) => {
        try {
            await axios.put(`${API_URL}/admin/users/${user.id}/active`, { is_active: !user.is_active });
            loadUsers();
        } catch (err) {
            setMessage(errorText(err));
        }
    };

    return (
        <div style={box}>
            <h3 style={{ marginBottom: 12 }}>Accounts ({users.length})</h3>
            {message && <div style={{ marginBottom: 12, fontSize: 13, fontWeight: 600 }}>{message}</div>}

            <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                    <thead>
                        <tr>
                            <th style={cell}>Name</th>
                            <th style={cell}>Email</th>
                            <th style={cell}>Role</th>
                            <th style={cell}>Status</th>
                            <th style={cell}>Projects</th>
                            <th style={cell}>Created</th>
                            <th style={cell}>Actions</th>
                        </tr>
                    </thead>
                    <tbody>
                        {users.map(user => (
                            <tr key={user.id}>
                                <td style={cell}>{user.name}</td>
                                <td style={cell}>{user.email}</td>
                                <td style={cell}>{user.role}</td>
                                <td style={cell}>{user.is_active ? 'Active' : 'Disabled'}</td>
                                <td style={cell}>{user.project_count}</td>
                                <td style={cell}>{user.created_at ? new Date(user.created_at).toLocaleDateString() : ''}</td>
                                <td style={cell}>
                                    <button className="btn-secondary" onClick={() => setPassword(user)}>Set password</button>{' '}
                                    <button className="btn-secondary" onClick={() => changeRole(user)}
                                        disabled={user.id === currentUser?.id}>
                                        {user.role === 'admin' ? 'Make user' : 'Make admin'}
                                    </button>{' '}
                                    <button className="btn-secondary" onClick={() => changeActive(user)}
                                        disabled={user.id === currentUser?.id}>
                                        {user.is_active ? 'Disable' : 'Enable'}
                                    </button>
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            <h4 style={{ margin: '20px 0 10px' }}>Create an account</h4>
            <form onSubmit={createUser} style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                <input style={input} placeholder="Name" value={newUser.name} required
                    onChange={e => setNewUser({ ...newUser, name: e.target.value })} />
                <input style={input} type="email" placeholder="Email" value={newUser.email} required
                    onChange={e => setNewUser({ ...newUser, email: e.target.value })} />
                <input style={input} type="password" placeholder="Password (min 8)" value={newUser.password} required
                    onChange={e => setNewUser({ ...newUser, password: e.target.value })} />
                <select style={input} value={newUser.role}
                    onChange={e => setNewUser({ ...newUser, role: e.target.value })}>
                    <option value="user">User</option>
                    <option value="admin">Admin</option>
                </select>
                <button className="btn-primary" type="submit">Create</button>
            </form>
        </div>
    );
}

// ── Projects that belong to nobody ───────────────────────────────
// In the database, but no account can see them on screen (no owner, or the owner is gone).
function OrphanProjects() {
    const [items, setItems] = useState([]);
    const [selected, setSelected] = useState([]);   // project ids
    const [scanned, setScanned] = useState(false);
    const [busy, setBusy] = useState(false);
    const [message, setMessage] = useState('');

    const scan = async () => {
        setBusy(true);
        setMessage('');
        try {
            const res = await axios.get(`${API_URL}/admin/orphan-projects`);
            setItems(res.data.items);
            setSelected([]);
            setScanned(true);
        } catch (err) {
            setMessage(errorText(err));
        }
        setBusy(false);
    };

    const toggle = (id) => {
        setSelected(selected.includes(id) ? selected.filter(x => x !== id) : [...selected, id]);
    };

    const deleteSelected = async () => {
        const ok = window.confirm(
            `Delete ${selected.length} project(s) for good, with all their images, annotations and trained models? This cannot be undone.`
        );
        if (!ok) return;
        setBusy(true);
        try {
            const res = await axios.post(`${API_URL}/admin/orphan-projects/delete`, { ids: selected });
            const failed = res.data.failed || [];
            setMessage(`Deleted ${res.data.deleted.length} project(s).` + (failed.length ? ` ${failed.length} skipped (${failed[0].reason}).` : ''));
        } catch (err) {
            setMessage(errorText(err));
        }
        setBusy(false);
        scan();
    };

    return (
        <div style={box}>
            <h3 style={{ marginBottom: 6 }}>Projects nobody can see</h3>
            <p style={{ fontSize: 13, opacity: 0.8, marginBottom: 12 }}>
                Projects that are still in the server database but belong to no account, so they do not
                show on anyone's screen. Select the ones to delete permanently.
            </p>
            <button className="btn-primary" onClick={scan} disabled={busy}>
                {busy ? 'Working...' : 'Scan the server'}
            </button>
            {message && <div style={{ marginTop: 12, fontSize: 13, fontWeight: 600 }}>{message}</div>}

            {scanned && items.length === 0 && (
                <div style={{ marginTop: 12, fontSize: 13 }}>No hidden projects found.</div>
            )}

            {items.length > 0 && (
                <div style={{ marginTop: 14 }}>
                    <button className="btn-secondary" onClick={() => setSelected(selected.length === items.length ? [] : items.map(i => i.id))} disabled={busy}>
                        {selected.length === items.length ? 'Clear selection' : 'Select all'}
                    </button>{' '}
                    <button className="btn-secondary" onClick={deleteSelected} disabled={busy || selected.length === 0}
                        style={{ color: '#dc143c', borderColor: '#dc143c' }}>
                        Delete selected{selected.length ? ` (${selected.length})` : ''}
                    </button>
                    <table style={{ width: '100%', borderCollapse: 'collapse', marginTop: 10 }}>
                        <tbody>
                            {items.map(item => (
                                <tr key={item.id}>
                                    <td style={cell}>
                                        <input type="checkbox" checked={selected.includes(item.id)}
                                            onChange={() => toggle(item.id)} disabled={busy} />
                                    </td>
                                    <td style={cell}>{item.name}</td>
                                    <td style={cell}>{item.image_count} image(s)</td>
                                    <td style={cell}>{item.created_at ? new Date(item.created_at).toLocaleDateString() : ''}</td>
                                    <td style={{ ...cell, wordBreak: 'break-all', opacity: 0.6 }}>{item.id}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            )}
        </div>
    );
}

// ── Leftover data on the disk ────────────────────────────────────
function Leftovers() {
    const [items, setItems] = useState([]);
    const [totalBytes, setTotalBytes] = useState(0);
    const [selected, setSelected] = useState([]);   // keys like "models:<id>"
    const [scanned, setScanned] = useState(false);
    const [busy, setBusy] = useState(false);
    const [message, setMessage] = useState('');

    const keyOf = (item) => `${item.kind}:${item.id}`;

    const scan = async () => {
        setBusy(true);
        setMessage('');
        try {
            const res = await axios.get(`${API_URL}/admin/leftovers`);
            setItems(res.data.items);
            setTotalBytes(res.data.total_bytes);
            setSelected([]);
            setScanned(true);
        } catch (err) {
            setMessage(errorText(err));
        }
        setBusy(false);
    };

    const toggle = (item) => {
        const key = keyOf(item);
        setSelected(selected.includes(key) ? selected.filter(k => k !== key) : [...selected, key]);
    };

    const toggleAll = () => {
        setSelected(selected.length === items.length ? [] : items.map(keyOf));
    };

    const selectedItems = items.filter(item => selected.includes(keyOf(item)));
    const selectedBytes = selectedItems.reduce((sum, item) => sum + item.bytes, 0);

    const deleteSelected = async () => {
        const ok = window.confirm(
            `Delete ${selectedItems.length} folder(s) (${formatSize(selectedBytes)}) from the disk for good? This cannot be undone.`
        );
        if (!ok) return;
        setBusy(true);
        try {
            const res = await axios.post(`${API_URL}/admin/leftovers/delete`, {
                items: selectedItems.map(item => ({ kind: item.kind, id: item.id })),
            });
            const failed = res.data.failed || [];
            setMessage(`Freed ${formatSize(res.data.freed_bytes)}.` +
                (failed.length ? ` ${failed.length} could not be deleted (${failed[0].reason}).` : ''));
        } catch (err) {
            setMessage(errorText(err));
        }
        setBusy(false);
        scan();
    };

    return (
        <div style={box}>
            <h3 style={{ marginBottom: 6 }}>Leftover project data</h3>
            <p style={{ fontSize: 13, opacity: 0.8, marginBottom: 12 }}>
                When a project is deleted from the screen, its image or model folders can stay on the server.
                Scan to find the folders whose project no longer exists, then delete the ones you select.
            </p>
            <button className="btn-primary" onClick={scan} disabled={busy}>
                {busy ? 'Working...' : 'Scan the server'}
            </button>
            {message && <div style={{ marginTop: 12, fontSize: 13, fontWeight: 600 }}>{message}</div>}

            {scanned && items.length === 0 && (
                <div style={{ marginTop: 12, fontSize: 13 }}>Nothing left over. The server is clean.</div>
            )}

            {items.length > 0 && (
                <div style={{ marginTop: 14 }}>
                    <div style={{ fontSize: 13, marginBottom: 8 }}>
                        {items.length} folder(s), {formatSize(totalBytes)} in total.
                    </div>
                    <button className="btn-secondary" onClick={toggleAll} disabled={busy}>
                        {selected.length === items.length ? 'Clear selection' : 'Select all'}
                    </button>{' '}
                    <button className="btn-secondary" onClick={deleteSelected} disabled={busy || selected.length === 0}
                        style={{ color: "#dc143c", borderColor: "#dc143c" }}>
                        Delete selected{selected.length ? ` (${formatSize(selectedBytes)})` : ''}
                    </button>
                    <table style={{ width: '100%', borderCollapse: 'collapse', marginTop: 10 }}>
                        <tbody>
                            {items.map(item => (
                                <tr key={keyOf(item)}>
                                    <td style={cell}>
                                        <input type="checkbox" checked={selected.includes(keyOf(item))}
                                            onChange={() => toggle(item)} disabled={busy} />
                                    </td>
                                    <td style={cell}>{item.kind === 'images' ? 'Uploaded images' : 'Trained models'}</td>
                                    <td style={{ ...cell, wordBreak: 'break-all' }}>{item.id}</td>
                                    <td style={cell}>{formatSize(item.bytes)}</td>
                                    <td style={cell}>{item.modified ? new Date(item.modified).toLocaleDateString() : ''}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            )}
        </div>
    );
}

export default function AdminPanel({ currentUser }) {
    return (
        <div style={{ maxWidth: 1100, margin: '0 auto', padding: '24px 20px' }}>
            <h2 style={{ marginBottom: 16 }}>Admin</h2>
            <Accounts currentUser={currentUser} />
            <OrphanProjects />
            <Leftovers />
        </div>
    );
}
