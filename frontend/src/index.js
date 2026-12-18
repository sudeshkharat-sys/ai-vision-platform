import React from 'react';
import ReactDOM from 'react-dom/client';
import './index.css';
import App from './App';
import reportWebVitals from './reportWebVitals';

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

// Small build label (bottom-right) so you can always tell which build is running.
// build.bat sets REACT_APP_BUILD_ID (git commit + date); plain dev runs show "dev".
const buildLabel = document.createElement('div');
buildLabel.textContent = `build ${process.env.REACT_APP_BUILD_ID || 'dev'}`;
buildLabel.style.cssText =
  'position:fixed;right:8px;bottom:4px;font-size:10px;color:#888;opacity:0.7;z-index:99999;pointer-events:none;';
document.body.appendChild(buildLabel);

// If you want to start measuring performance in your app, pass a function
// to log results (for example: reportWebVitals(console.log))
// or send to an analytics endpoint. Learn more: https://bit.ly/CRA-vitals
reportWebVitals();
