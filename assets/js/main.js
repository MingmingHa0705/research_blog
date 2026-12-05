const root = document.documentElement;
const themeButton = document.querySelector('.theme-toggle');
const navButton = document.querySelector('.nav-toggle');
const nav = document.querySelector('.site-nav');

themeButton?.addEventListener('click', () => {
  const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
  root.dataset.theme = next;
  localStorage.setItem('theme', next);
});

navButton?.addEventListener('click', () => {
  const open = navButton.getAttribute('aria-expanded') === 'true';
  navButton.setAttribute('aria-expanded', String(!open));
  nav?.classList.toggle('is-open', !open);
});


