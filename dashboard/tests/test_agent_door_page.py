#!/usr/bin/env python3
"""The Agent view frames nothing before this cockpit's own relay has answered this browser, and where it does not
answer, says why and what opens it.

The view framed http://<the host typed>:30091 whatever was there: a grey screen by localhost on the box's own display
(2026-11-30), through a tunnel, by the LAN address; another program's page, given the session, where that port is
someone else's; nothing in a page that came over https. The note above it named one address, with the port of the page."""
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pagejs  # noqa: E402

HELPERS = r"""
const wrap = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, {data: v, ts: Date.now() / 1000}]));
const feed = o => apply(wrap(o));
const L = (addr, error) => ({addr, listening: !error, error: error || null, since: null});
const AGENT = (over = {}) => ({enabled: true, server: {healthy: true, version: '2.3.2'}, unit: {active: 'active'}, unit_installed: true,
  pinned: '2.3.2', cockpit: {bind: '0.0.0.0', port: 30090, user: 'ada', host: 'spark-ab12'},
  relay: {id: 'mine', port: 30091, listening: true, bind: '100.64.0.7', error: null, listeners: [L('127.0.0.1'), L('100.64.0.7')]}, ...over});
const HERE = (local, peer, more = {}) => ({local, peer: peer || local, proxied: false, listeners: [], ...more});
// what answers where: {origin: {relay, session}} for a relay, 'other' for another program (no page may read it); nothing else answers
let NET = {}; const asked = [];
__fetch = (url, init) => {
  const m = String(url).match(/^(https?:\/\/[^/]+)\/(.*)$/);
  if (!m) return url === '/api/actions' ? __response(SIGNED_IN ? 200 : 401, {}) : new Promise(() => {});
  asked.push([m[1], m[2], init.credentials, init.mode || 'cors']);
  const who = NET[m[1]];
  if (!who || (who === 'other' && init.mode !== 'no-cors')) return Promise.reject(new TypeError('Failed to fetch'));
  return who === 'other' ? {ok: false, status: 0} : __response(200, {relay: who.relay, session: init.credentials === 'include' && who.session !== false});
};
let SIGNED_IN = true;
const settle = async () => { for (let i = 0; i < 12; i++) await __settle(); };
const src = () => ($('ag-iframe') ? $('ag-iframe').src : null);
const panel = () => $('ag-msg').hidden ? null : {why: $('ag-msg-text').textContent,
  links: [...$('ag-ways').querySelectorAll('a')].map(a => a.href), cmds: [...$('ag-ways').querySelectorAll('pre')].map(p => p.textContent),
  says: [...$('ag-ways').querySelectorAll('p')].map(p => p.textContent)};
const open = async (here, agent) => { feed({here, agent: agent || AGENT()}); await settle(); };
const SEE = () => ({src: src(), panel: panel(), cap: $('ag-cap').textContent, max: document.body.classList.contains('agentmax'),
  shown: ['ag-open', 'ag-reload', 'ag-max'].filter(id => !$(id).hidden), asked});
"""


def run(test, body, at="http://localhost:30090", **opts):
    m = re.match(r"(https?:)//(\[[^\]]+\]|[^:/]+)(?::(\d+))?$", at)
    loc = {"hash": "#agent", "protocol": m[1], "hostname": m[2], "port": m[3] or "", "origin": at, "href": at + "/#agent"}
    return pagejs.run(test, HELPERS + body, opts={"location": loc, **opts})


class ItFramesItsOwnRelay(unittest.TestCase):
    def test_an_explicit_opt_out_uses_no_relay_and_explains_how_to_enable_it(self):
        r = run(self, """
          feed({agent:{enabled:false,opted_out:true,relay:{listening:false,port:0,listeners:[]}}});
          await settle();
          report({asked,line:$('ag-line').textContent,help:$('ag-msg').textContent,restart:$('ag-restart').hidden});
        """)
        self.assertEqual(r["asked"], [])
        self.assertTrue(r["restart"])
        self.assertIn("disabled", r["line"])
        self.assertIn("--with-opencode", r["help"])

    def test_by_localhost_on_the_box(self):
        r = run(self, r"""
        NET['http://localhost:30091'] = {relay: 'mine'};
        await open(HERE('127.0.0.1')); report(SEE());
        """)
        self.assertEqual((r["src"], r["panel"], r["cap"]), ("http://localhost:30091/", None, "ready"))
        self.assertEqual(r["shown"], ["ag-open", "ag-reload", "ag-max"])
        # who answers is asked without the session, and the session follows only to this cockpit's own relay
        self.assertEqual([a[1:3] for a in r["asked"]], [["__cockpit/relay", "omit"], ["__cockpit/relay", "include"]])

    def test_by_a_name_of_the_tailnet(self):
        # it worked, under a note that said the relay did not answer there
        r = run(self, r"""
        NET['http://spark.tail0.ts.net:30091'] = {relay: 'mine'};
        await open(HERE('100.64.0.7', '100.64.0.9')); report(SEE());
        """, at="http://spark.tail0.ts.net:30090")
        self.assertEqual((r["src"], r["panel"]), ("http://spark.tail0.ts.net:30091/", None))

    def test_on_the_port_after_the_pages_when_a_tunnel_moved_it(self):
        r = run(self, r"""
        NET['http://localhost:30091'] = {relay: 'the other box'}; NET['http://localhost:31091'] = {relay: 'mine'};
        await open(HERE('127.0.0.1')); report(SEE());
        """, at="http://localhost:31090")
        self.assertEqual(r["src"], "http://localhost:31091/")
        self.assertNotIn(["http://localhost:30091", "__cockpit/relay", "include", "cors"], r["asked"],
                         "the session went to the other box's relay")

    def test_over_https_behind_a_proxy(self):
        r = run(self, r"""
        NET['https://spark.example:444'] = {relay: 'mine'};
        await open(HERE('127.0.0.1', '127.0.0.1', {proxied: true})); report(SEE());
        """, at="https://spark.example")
        self.assertEqual(r["src"], "https://spark.example:444/")

    def test_the_frame_is_kept_and_not_asked_again(self):
        r = run(self, r"""
        NET['http://localhost:30091'] = {relay: 'mine'};
        await open(HERE('127.0.0.1')); const n = asked.length, f = $('ag-iframe');
        await __advance(20000); await open(HERE('127.0.0.1')); showView('now'); showView('agent'); await settle();
        report({again: asked.length - n, same: f === $('ag-iframe')});
        """)
        self.assertEqual(r, {"again": 0, "same": True})

    def test_a_cockpit_process_older_than_the_page(self):
        # it says no identity, and its policy lets the page ask no one: framed as before
        r = run(self, r"""
        await open(undefined, AGENT({relay: {port: 30091, listening: true, bind: '100.64.0.7', error: null}})); report(SEE());
        """)
        self.assertEqual((r["src"], r["asked"]), ("http://localhost:30091/", []))


class ItSaysWhyAndWhatOpensIt(unittest.TestCase):
    def see(self, body, **kw):
        r = run(self, body + "\nreport(SEE());", **kw)
        self.assertIsNone(r["src"], "a frame on a port where the relay does not answer")
        self.assertEqual((r["cap"], r["shown"]), ("out of reach", []))
        return r["panel"]

    def test_a_tunnel_of_the_cockpits_port_alone(self):
        p = self.see("await open(HERE('127.0.0.1'));")
        self.assertIn("You came through a tunnel", p["why"])
        self.assertEqual(p["cmds"], ["ssh -N -L 30091:127.0.0.1:30091 ada@spark-ab12"])
        self.assertIn("With NVIDIA Sync: Settings, Custom, Add New, port 30091.", p["says"])
        self.assertEqual(p["links"], ["http://100.64.0.7:30090/#agent"])

    def test_a_tunnel_on_another_port_of_the_computer(self):
        p = self.see("await open(HERE('127.0.0.1'));", at="http://localhost:8090")
        self.assertEqual(p["cmds"], ["ssh -N -L 8091:127.0.0.1:30091 ada@spark-ab12"])
        self.assertNotIn("NVIDIA Sync", " ".join(p["says"]), "Sync keeps a port's number on both sides")

    def test_another_program_on_that_port_of_the_computer(self):
        for what in ("'other'", "{relay: 'the other box'}"):
            with self.subTest(what=what):
                p = self.see(f"NET['http://localhost:30091'] = {what}; await open(HERE('127.0.0.1'));")
                self.assertIn("is another program, not this cockpit's relay", p["why"])
                self.assertEqual(p["cmds"], ["ssh -N -L 31090:127.0.0.1:30090 -L 31091:127.0.0.1:30091 ada@spark-ab12"])
                self.assertIn("http://localhost:31090/#agent", " ".join(p["says"]))

    def test_the_address_of_the_lan(self):
        p = self.see("await open(HERE('192.168.1.20', '192.168.1.30'));", at="http://spark-ab12.local:30090")
        self.assertIn("answers only on 127.0.0.1 and 100.64.0.7, and you opened the cockpit at spark-ab12.local (192.168.1.20)", p["why"])
        self.assertEqual(p["links"], ["http://100.64.0.7:30090/#agent", "http://localhost:30090/#agent"])
        self.assertEqual(p["cmds"], ["ssh -N -L 30090:127.0.0.1:30090 -L 30091:127.0.0.1:30091 ada@spark-ab12.local"])
        self.assertIn("On the box's own screen:", p["says"])

    def test_the_box_itself_by_another_of_its_names(self):
        # its .local name led to a container bridge on the reference box, and a name to 127.0.1.1 on Ubuntu
        p = self.see("await open(HERE('172.19.0.1'));", at="http://spark-ab12.local:30090")
        self.assertEqual(p["says"][0], "You are on the box itself. Here, by localhost:")
        self.assertEqual((p["links"][0], p["cmds"]), ("http://localhost:30090/#agent", []))
        for local, at in (("127.0.1.1", "http://spark-ab12:30090"), ("127.0.0.2", "http://127.0.0.2:30090")):
            p = self.see(f"await open(HERE('{local}', '127.0.0.1'));", at=at)
            self.assertIn(f"at {local}, where the agent's relay does not listen", p["why"])
            self.assertEqual((p["links"][0], p["cmds"]), ("http://localhost:30090/#agent", []))

    def test_no_tailscale(self):
        p = self.see("""const a = AGENT(); a.relay.listeners = [L('127.0.0.1'), L(null, "no address for 'tailscale' yet (is tailscale up?)")];
        await open(HERE('192.168.1.20', '192.168.1.30'), a);""", at="http://192.168.1.20:30090")
        self.assertIn("answers only on 127.0.0.1, and", p["why"])
        self.assertEqual(p["links"], ["http://localhost:30090/#agent"])

    def test_a_link_only_where_the_cockpit_answers_too(self):
        p = self.see("const a = AGENT(); a.cockpit.bind = '192.168.1.20'; await open(HERE('192.168.1.20', '192.168.1.30'), a);",
                     at="http://192.168.1.20:30090")
        self.assertEqual(p["links"], ["http://localhost:30090/#agent"], "the cockpit does not listen on the tailnet here")

    def test_a_proxy(self):
        p = self.see("await open(HERE('127.0.0.1', '127.0.0.1', {proxied: true}));", at="https://spark.example")
        self.assertIn("came over https", p["why"])
        self.assertIn("https://spark.example:444 to http://127.0.0.1:30091, with WebSocket", p["says"][0])
        p = self.see("await open(HERE('127.0.0.1', '127.0.0.1', {proxied: true}));", at="https://spark.tail0.ts.net")
        self.assertEqual(p["cmds"], ["tailscale serve --bg --https=444 http://127.0.0.1:30091"])
        p = self.see("await open(HERE('127.0.0.1'));", at="http://spark.example")
        self.assertIn("a proxy at spark.example", p["why"])
        self.assertIn("http://spark.example:81 to http://127.0.0.1:30091", p["says"][0])

    def test_a_firewall_between(self):
        p = self.see("await open(HERE('100.64.0.7', '100.64.0.9'));", at="http://100.64.0.7:30090")
        self.assertIn("a firewall, or an access rule of the tailnet", p["why"])
        self.assertEqual(p["cmds"], ["sudo ufw allow 30091/tcp", "ssh -N -L 30090:127.0.0.1:30090 -L 30091:127.0.0.1:30091 ada@100.64.0.7"])

    def test_the_port_taken_where_the_page_came(self):
        p = self.see("""const a = AGENT(); a.relay.listeners = [L('127.0.0.1', 'cannot bind 127.0.0.1:30091: Address already in use'), L('100.64.0.7')];
        feed({config: {repo_dir: '/opt/alzeo'}}); await open(HERE('127.0.0.1'), a);""")
        self.assertIn("cannot bind 127.0.0.1:30091: Address already in use", p["why"])
        self.assertEqual(p["cmds"], ["sudo ss -ltnp 'sport = :30091'", "cd /opt/alzeo && AGENT_PORT=30191 dashboard/install-agent.sh"])
        self.assertEqual(p["links"], ["http://100.64.0.7:30090/#agent"])

    def test_the_port_taken_everywhere(self):
        r = run(self, r"""
        const a = AGENT(); a.relay = {...a.relay, listening: false, bind: null, error: 'cannot bind 100.64.0.7:30091: Address already in use', listeners: []};
        await open(HERE('127.0.0.1'), a); report(SEE());
        """)
        self.assertEqual((r["src"], r["cap"], r["panel"]["cmds"][0]), (None, "relay waiting", "sudo ss -ltnp 'sport = :30091'"))

    def test_a_browser_that_keeps_the_session_from_the_relay(self):
        p = self.see("NET['http://localhost:30091'] = {relay: 'mine', session: false}; await open(HERE('127.0.0.1'));")
        self.assertIn("your session does not reach it", p["why"])
        self.assertEqual(p["links"], ["http://localhost:30091/"])

    def test_a_session_that_ended_goes_to_the_sign_in(self):
        # past its 12 h, the page's event stream goes on: the frame showed a sign-in page whose link opened nothing
        r = run(self, r"""
        SIGNED_IN = false; NET['http://localhost:30091'] = {relay: 'mine', session: false};
        await open(HERE('127.0.0.1')); report({href: location.href, src: src()});
        """)
        self.assertEqual(r, {"href": "/login#agent", "src": None})

    def test_a_phone_is_not_put_in_fullscreen_over_the_reason(self):
        media = {"media": {"(max-width:980px)": True}}
        r = run(self, "await open(HERE('192.168.1.20', '192.168.1.30')); report(SEE());", at="http://192.168.1.20:30090", **media)
        self.assertEqual((r["max"], r["src"]), (False, None))
        r = run(self, "NET['http://100.64.0.7:30091'] = {relay: 'mine'}; await open(HERE('100.64.0.7', '100.64.0.9')); report(SEE());",
                at="http://100.64.0.7:30090", **media)
        self.assertEqual((r["max"], r["src"]), (True, "http://100.64.0.7:30091/"))


class ItLooksAgain(unittest.TestCase):
    def test_the_frame_opens_by_itself_once_the_tunnel_carries_it(self):
        r = run(self, r"""
        await open(HERE('127.0.0.1')); const shut = panel().cmds.length;
        feed({here: HERE('127.0.0.1'), agent: AGENT()}); await settle(); const soon = asked.length;
        NET['http://localhost:30091'] = {relay: 'mine'};
        await __advance(5100); await open(HERE('127.0.0.1'));
        report({shut, soon, src: src(), panel: panel()});
        """)
        self.assertEqual((r["shut"], r["src"], r["panel"]), (1, "http://localhost:30091/", None))
        self.assertEqual(r["soon"], 2, "asked again at once, at every sample of the state")

    def test_the_panel_is_not_drawn_again_while_it_says_the_same(self):
        r = run(self, r"""
        await open(HERE('127.0.0.1')); const pre = $('ag-ways').querySelector('pre');
        await __advance(5100); await open(HERE('127.0.0.1')); report(pre === $('ag-ways').querySelector('pre'));
        """)
        self.assertTrue(r, "a command being selected was taken away")

    def test_a_cockpit_started_again_is_looked_for_at_once(self):
        r = run(self, r"""
        await open(HERE('127.0.0.1'));
        const a = AGENT(); a.relay.id = 'next'; NET['http://localhost:30091'] = {relay: 'next'};
        await open(HERE('127.0.0.1'), a); report(src());
        """)
        self.assertEqual(r, "http://localhost:30091/")

    def test_nothing_is_asked_while_the_view_is_elsewhere(self):
        r = run(self, r"""
        showView('now'); await open(HERE('127.0.0.1')); await __advance(6000); await open(HERE('127.0.0.1'));
        const before = asked.length; NET['http://localhost:30091'] = {relay: 'mine'}; showView('agent'); await settle();
        report({before, src: src()});
        """)
        self.assertEqual(r, {"before": 0, "src": "http://localhost:30091/"})

    def test_reload_puts_the_reason_in_the_place_of_a_frame_out_of_reach(self):
        r = run(self, r"""
        NET['http://localhost:30091'] = {relay: 'mine'}; await open(HERE('127.0.0.1')); const first = src();
        NET = {}; $('ag-reload').click(); await settle();
        const shut = SEE(); NET['http://localhost:30091'] = {relay: 'mine'};
        await __advance(5100); await open(HERE('127.0.0.1'));
        report({first, shut: [shut.src, shut.cap, shut.panel.cmds.length], back: src()});
        """)
        self.assertEqual(r, {"first": "http://localhost:30091/", "shut": [None, "out of reach", 1], "back": "http://localhost:30091/"})

    def test_a_server_that_came_back_reloads_the_frame(self):
        r = run(self, r"""
        NET['http://localhost:30091'] = {relay: 'mine'}; await open(HERE('127.0.0.1')); const f = $('ag-iframe');
        let sets = 0; Object.defineProperty(f, 'src', {set(){ sets++; }, get(){ return 'http://localhost:30091/'; }});
        const down = AGENT(); down.server = {healthy: false, error: 'refused'};
        await open(HERE('127.0.0.1'), down); const msg = $('ag-msg').hidden;
        await open(HERE('127.0.0.1')); report({sets, down: msg, up: $('ag-msg').hidden, same: f === $('ag-iframe')});
        """)
        self.assertEqual(r, {"sets": 1, "down": False, "up": True, "same": True})


class TheCockpitsOwnAddress(unittest.TestCase):
    """A cockpit told to answer on an address the box has not (Tailscale down, its address changed) opens on the box, and
    the page says that it does not answer there."""

    def test_the_banner(self):
        for addr, how in (("100.64.0.7", "tailscale ip -4 | head -1"), ("192.168.1.20", "hostname -I | awk '{print $1}'")):
            with self.subTest(addr=addr):
                r = run(self, r"""
                feed({config: {repo_dir: '/opt/alzeo', periods: {}}, here: HERE('127.0.0.1', '127.0.0.1', {listeners: [L('127.0.0.1'), L('%s', 'cannot bind %s:30090: Cannot assign requested address')]})});
                report($('banners').textContent);
                """ % (addr, addr))
                self.assertIn(f"The cockpit does not answer on {addr}. Cannot bind {addr}:30090: Cannot assign requested address.", r)
                self.assertIn(f'cd /opt/alzeo && DASH_BIND="$({how})" dashboard/install-dashboard.sh', r)

    def test_none_when_it_answers_or_when_the_loopback_alone_is_taken(self):
        for rows in ("[L('127.0.0.1'), L('100.64.0.7')]", "[L('127.0.0.1', 'taken'), L('100.64.0.7')]", "[L('::1', 'taken'), L('127.0.0.1'), L('100.64.0.7')]", "[]"):
            with self.subTest(rows=rows):
                r = run(self, "feed({config: {periods: {}}, here: HERE('127.0.0.1', '127.0.0.1', {listeners: %s})}); report($('banners').textContent);" % rows)
                self.assertNotIn("does not answer on", r)


class TheSignInComesBackToTheView(unittest.TestCase):
    """The panel's links name the view (http://localhost:30090/#agent) and the session is kept per host: whoever follows
    one signs in there, and landed on Now."""

    def signs_in(self, pathname, hash_):
        markup = (pagejs.STATIC / "login.html").read_text()
        return pagejs.run(self, r"""
        let reloaded = 0; location.reload = () => { reloaded++; };
        __fetch = async () => __response(200, {ok: true});
        $$('k').value = 'key'; $$('f').dispatchEvent({type: 'submit'}); for (let i = 0; i < 6; i++) await __settle();
        report({reloaded, href: location.href});
        """.replace("$$", "document.getElementById"), scripts=("login.js",), markup=markup,
            opts={"location": {"pathname": pathname, "hash": hash_, "href": "unmoved"}})

    def test_both_ways_to_the_sign_in_page(self):
        self.assertEqual(self.signs_in("/", "#agent"), {"reloaded": 1, "href": "unmoved"}, "/ itself, whose hash stays")
        self.assertEqual(self.signs_in("/login", "#agent"), {"reloaded": 0, "href": "/#agent"})
        self.assertEqual(self.signs_in("/login", ""), {"reloaded": 0, "href": "/"})


class TheSignInPageIsReadAsAPage(unittest.TestCase):
    """The sign-in page had no main landmark and no heading, and its error was tied to no field (accessibility audit,
    2026-12-07): a heading in a main, and the key field invalid while the error under it, its description, says why."""

    def test_its_landmark_heading_and_a_wrong_key(self):
        markup = (pagejs.STATIC / "login.html").read_text()
        self.assertRegex(markup, r'<main>\s*<h1 class="sr">Sign in to the Alzeo cockpit</h1>\s*<form class="gate" id="f">')
        self.assertRegex(markup, r'<input class="input code" id="k" [^>]*aria-describedby="e">')
        self.assertRegex(markup, r'<input class="input code" id="c" [^>]*aria-describedby="e">')
        self.assertRegex(markup, r'</form>\s*</main>')
        r = pagejs.run(self, r"""
        __fetch = async () => __response(403, {error: 'wrong key'});
        $$('k').value = 'nope'; $$('f').dispatchEvent({type: 'submit'}); for (let i = 0; i < 6; i++) await __settle();
        const wrong = {invalid: $$('k').getAttribute('aria-invalid'), said: $$('e').textContent};
        __fetch = async () => new Promise(() => {});
        $$('f').dispatchEvent({type: 'submit'}); await __settle();
        report({wrong, again: $$('k').getAttribute('aria-invalid')});
        """.replace("$$", "document.getElementById"), scripts=("login.js",), markup=markup)
        self.assertEqual(r["wrong"], {"invalid": "true", "said": "Wrong key."})
        self.assertIsNone(r["again"], "a new attempt clears it")

    def test_a_code_in_place_of_the_key_and_a_session_kept_30_days_when_asked(self):
        """The key, 48 characters, was copied from a terminal at each start of the browser and every 12 hours: a code that
        dashboard/cockpit-code.py gives on the box signs in, in a field of its own (its digits read aloud, never kept by a
        password manager as the cockpit's password: review of v1.64.3), and a box asks to keep the session 30 days."""
        markup = (pagejs.STATIC / "login.html").read_text()
        self.assertIn('<label for="c">Sign-in code</label>', markup)
        self.assertRegex(markup, r'<input class="input code" id="c" type="text" inputmode="numeric" autocomplete="one-time-code"')
        self.assertIn('<label for="k">Or the API key</label>', markup)
        self.assertRegex(markup, r'<input class="input code" id="k" type="password" autocomplete="current-password"')
        self.assertIn("<code>./dashboard/cockpit-code.py</code> gives one, valid once for 10 minutes", markup)
        self.assertIn('<label class="remember"><input type="checkbox" id="r"> Keep me signed in on this browser for 30 days</label>', markup)
        r = pagejs.run(self, r"""
        const sent = [];
        __fetch = async (url, init) => { sent.push(JSON.parse(init.body)); return __response(403, {error: 'bad key'}); };
        $$('c').value = ' 4829 1735 '; $$('f').dispatchEvent({type: 'submit'}); for (let i = 0; i < 4; i++) await __settle();
        const said = $$('e').textContent, invalid = [$$('c').getAttribute('aria-invalid'), $$('k').getAttribute('aria-invalid')];
        $$('r').checked = true; $$('f').dispatchEvent({type: 'submit'}); for (let i = 0; i < 4; i++) await __settle();
        $$('c').value = ''; $$('k').value = ''; $$('f').dispatchEvent({type: 'submit'}); for (let i = 0; i < 4; i++) await __settle();
        report({sent, said, invalid, empty: $$('e').textContent, emptyInvalid: $$('c').getAttribute('aria-invalid')});
        """.replace("$$", "document.getElementById"), scripts=("login.js",), markup=markup)
        self.assertEqual(r["sent"], [{"code": "4829 1735", "remember": False}, {"code": "4829 1735", "remember": True}],
                         "nothing sent for empty fields")
        self.assertEqual(r["said"], "Wrong code: a code works once, within 10 minutes of being given, and not after the "
                                    "cockpit restarts.")
        self.assertEqual(r["invalid"], ["true", None], "the code's field is the one in question")
        self.assertEqual((r["empty"], r["emptyInvalid"]), ("Type a sign-in code, or the API key.", "true"))

    def test_a_word_the_page_left_is_said_here(self):
        """A sign-out that did not run, or one with a part that could not be, said here once, then forgotten (code review
        of v1.64.3); set once the page is loaded, and the field it describes focused, so that a screen reader reads it
        (eighth code review); nothing on a plain visit."""
        markup = (pagejs.STATIC / "login.html").read_text()
        body = ("await __advance(10); for (let i = 0; i < 3; i++) await __settle();\n"
                "report({said: document.getElementById('e').textContent, left: sessionStorage.getItem('cockpit.login-notice'), "
                "focus: document.activeElement ? document.activeElement.id : null});")
        r = pagejs.run(self, body, scripts=("login.js",), markup=markup,
                       setup="sessionStorage.setItem('cockpit.login-notice', 'a word from the page');")
        self.assertEqual(r, {"said": "a word from the page", "left": None, "focus": "c"})
        r = pagejs.run(self, body, scripts=("login.js",), markup=markup)
        self.assertEqual((r["said"], r["left"]), ("", None))

    def test_both_go_when_both_fields_are_filled(self):
        """A code refused stays in its field, and went again ahead of the key typed after it (second code review of
        v1.64.3); then the key went alone, and a stale one a password manager filled hid a valid code (fifth): both go,
        and the server tries the key, then the code."""
        markup = (pagejs.STATIC / "login.html").read_text()
        r = pagejs.run(self, r"""
        const sent = [];
        __fetch = async (url, init) => { const b = JSON.parse(init.body); sent.push([b.key, b.code]); return __response(403, {error: 'bad key'}); };
        $$('c').value = '1234 5678'; $$('k').value = 'the key'; $$('f').dispatchEvent({type: 'submit'});
        for (let i = 0; i < 4; i++) await __settle();
        report({sent, said: $$('e').textContent, invalid: [$$('c').getAttribute('aria-invalid'), $$('k').getAttribute('aria-invalid')]});
        """.replace("$$", "document.getElementById"), scripts=("login.js",), markup=markup)
        self.assertEqual(r, {"sent": [["the key", "1234 5678"]],
                             "said": "Neither the key nor the code signs in: a code works once, within 10 minutes of being "
                                     "given, and not after the cockpit restarts.",
                             "invalid": ["true", "true"]})

if __name__ == "__main__":
    unittest.main(verbosity=2)
