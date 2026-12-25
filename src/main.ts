import './styles/main.css';
import { ViewerApp } from './app/ViewerApp.js';
import { showStartupError } from './app/StartupErrorPage.js';

const app = new ViewerApp();
app.initialize().catch((err) => {
    console.error('Failed to initialize viewer:', err);
    showStartupError(err);
});

// Vite HMR: dispose old instance so event listeners don't leak
if (import.meta.hot) {
    import.meta.hot.dispose(() => {
        app.dispose();
    });
}
