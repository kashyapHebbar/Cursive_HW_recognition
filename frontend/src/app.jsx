import { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowUpRight,
  ArrowLeft,
  ChevronDown,
  CircleHelp,
  Upload,
  FileText,
  Image as Picture,
  Copy,
  Check,
  X,
  Download,
  ScanLine,
  LoaderCircle,
  Minus,
  Plus,
  Maximize,
  CircleAlert,
  Undo2,
  Languages,
  Rows3,
  LockKeyhole,
  Printer,
  Type,
} from "lucide-react";
import "./styles.css";

const samples = [
  {
    id: "en",
    label: "English",
    layout: "page",
    name: "English note",
    reference: "Because · be doing",
  },
  {
    id: "hi",
    label: "Hindi",
    layout: "line",
    name: "Hindi word",
    reference: "एक-डेढ़",
  },
  {
    id: "kn",
    label: "Kannada",
    layout: "line",
    name: "Kannada word",
    reference: "ನಾಟಕಕ್ಕೆ",
  },
];
const formats = ["txt", "docx", "json", "pdf"];
const languages = {
  en: "English",
  hi: "Hindi",
  kn: "Kannada",
  auto: "Auto per line",
};
const sizes = (n) =>
  n < 1048576
    ? Math.max(1, Math.round(n / 1024)) + " KB"
    : (n / 1048576).toFixed(1) + " MB";
function save(blob, name) {
  const el = document.createElement("a");
  el.href = URL.createObjectURL(blob);
  el.download = name;
  el.click();
  setTimeout(() => URL.revokeObjectURL(el.href), 5000);
}
function Logo() {
  return (
    <span className="brand">
      <svg
        width="42"
        height="39"
        viewBox="0 0 45 39"
        fill="none"
        aria-hidden="true"
      >
        <path
          d="M2 30C12 25 32 2 24 3 17 4 4 32 11 31 16 30 23 14 27 15 31 16 19 29 25 27 31 25 33 16 36 17 38 18 34 25 42 20M9 36Q24 30 39 31"
          stroke="currentColor"
          strokeWidth="3.2"
          strokeLinecap="round"
        />
      </svg>
      Inkline
    </span>
  );
}
function Illustration() {
  return (
    <div className="art" aria-hidden="true">
      <div className="sheet blue" />
      <div className="sheet paper">
        <span>Hello!</span>
        <svg viewBox="0 0 88 14">
          <path
            d="M2 11Q32 1 85 6Q54 4 26 12"
            fill="none"
            stroke="#2a54d5"
            strokeWidth="1.8"
            strokeLinecap="round"
          />
        </svg>
      </div>
      <div className="pencil">
        <i />
      </div>
      <svg
        className="rays"
        width="206"
        height="145"
        viewBox="0 0 206 145"
        fill="none"
        stroke="#3666ef"
        strokeWidth="2.7"
        strokeLinecap="round"
      >
        <path d="M18 61l-11 -4 M24 50l-13 -11 M33 41l-5 -12 M169 107l11 1 M164 118l12 8 M157 125l4 11" />
      </svg>
    </div>
  );
}
function Start({ choose, receive, sample, busy }) {
  const [drag, setDrag] = useState(false);
  return (
    <main className="start">
      <h1>
        Handwriting to{" "}
        <em>
          text
          <svg viewBox="0 0 105 14" aria-hidden="true">
            <path
              d="M2 11Q42 -1 103 6Q61 4 31 12"
              fill="none"
              stroke="currentColor"
              strokeWidth="3"
              strokeLinecap="round"
            />
          </svg>
        </em>
      </h1>
      <p className="intro">
        Turn handwritten notes in English, Hindi, or Kannada into editable text.
      </p>
      <div
        className={"drop " + (drag ? "drag" : "")}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget)) setDrag(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          receive(e.dataTransfer.files[0]);
        }}
        onClick={choose}
      >
        <Illustration />
        <h2>{drag ? "Release to upload" : "Drop your image or PDF here"}</h2>
        <div className="sub">JPG, PNG, WebP or PDF · up to 15 MB</div>
        <button className="primary browse" disabled={busy}>
          <Upload />
          Choose file
        </button>
      </div>
      <div className="sampleHeading">
        <h2>Try a sample</h2>
        <span>
          or paste an image{" "}
          <kbd>{/Mac/.test(navigator.platform) ? "⌘" : "Ctrl"}</kbd>
          <kbd>V</kbd>
        </span>
      </div>
      <div className="samples">
        {samples.map((s) => (
          <button key={s.id} disabled={busy} onClick={() => sample(s)}>
            <span className={"thumb " + s.id}>
              <img src={"./assets/" + s.id + ".jpg"} alt="" />
            </span>
            <span>{s.label}</span>
            <ArrowUpRight />
          </button>
        ))}
      </div>
      <p className="privacy">
        <LockKeyhole />
        Processed on this server. Uploaded files aren’t saved by the editor.
      </p>
    </main>
  );
}
function Options({ value, onChange, options, label, icon: Icon, disabled }) {
  return (
    <label className="option">
      <Icon />
      {options[value]}
      <ChevronDown />
      <select
        aria-label={label}
        disabled={disabled}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {Object.entries(options).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
      </select>
    </label>
  );
}
function Help({ close }) {
  const ref = useRef(null);
  useEffect(() => {
    ref.current.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      onClose={close}
      onClick={(e) => {
        if (e.target === ref.current) ref.current.close();
      }}
    >
      <div className="help">
        <div className="row">
          <h2>How to use Inkline</h2>
          <button aria-label="Close" onClick={() => ref.current.close()}>
            <X />
          </button>
        </div>
        <h3>1. Choose your document</h3>
        <p>
          Drop an upright photo or a PDF of up to 10 pages. Clear lighting and a
          single column work best.
        </p>
        <h3>2. Set the language and layout</h3>
        <p>
          Choose Page for notes or Single line for a word or sentence. Pick the
          language if you know it. Auto compares the three engines for each line
          and can misidentify scripts.
        </p>
        <h3>3. Review and export</h3>
        <p>
          Check the editable text against the source. Line review shows the
          original predictions. The model scores are estimates, not a guarantee.
          Copy your changes or export a file before leaving.
        </p>
        <a href="./assets/credits.txt" target="_blank" rel="noreferrer">
          Sample and software credits <ArrowUpRight />
        </a>
      </div>
    </dialog>
  );
}
function Reader({ item, leave, notice, dirty }) {
  const { file, url } = item;
  const [language, setLanguage] = useState(item.lang),
    [layout, setLayout] = useState(item.layout);
  const [zoom, setZoom] = useState(100),
    [review, setReview] = useState(false),
    [menu, setMenu] = useState(false);
  const [result, setResult] = useState(null),
    [text, setText] = useState(""),
    [busy, setBusy] = useState(false),
    [copied, setCopied] = useState(false);
  const editor = useRef(null),
    abort = useRef(null),
    exportBox = useRef(null);
  const pdf =
    file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
  const changed =
    result && (language !== result.lang || layout !== result.layout);
  const lines =
    result?.data.pages.flatMap((p) =>
      p.lines.map((l) => ({ ...l, page: p.page })),
    ) || [];
  function edit(v) {
    setText(v);
    dirty.current = v !== (result?.data.text ?? "");
  }
  async function run() {
    if (
      busy ||
      (dirty.current &&
        !confirm("Replace your edits with a new transcription?"))
    )
      return;
    setBusy(true);
    setReview(false);
    notice("");
    const body = new FormData();
    body.append("file", file);
    abort.current = new AbortController();
    try {
      const r = await fetch(
        "recognize?lang=" + language + "&layout=" + layout,
        { method: "POST", body, signal: abort.current.signal },
      );
      if (!r.ok) {
        const problem = await r.json().catch(() => ({}));
        throw Error(
          typeof problem.detail === "string"
            ? problem.detail
            : "Could not read the document. Try a smaller, clearer image.",
        );
      }
      const data = await r.json();
      setResult({ data, lang: language, layout });
      setText(data.text);
      dirty.current = false;
      if (!data.text.trim())
        notice("No text detected. Try Single line or a closer crop.");
    } catch (e) {
      if (e.name !== "AbortError") notice(e.message);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    window.scrollTo(0, 0);
    if (item.auto) run();
    function dismiss(e) {
      if (!exportBox.current?.contains(e.target) || e.key === "Escape")
        setMenu(false);
    }
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("keydown", dismiss);
    return () => {
      abort.current?.abort();
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("keydown", dismiss);
    };
  }, []);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      setReview(false);
      await new Promise((resolve) => requestAnimationFrame(resolve));
      editor.current?.select();
      if (!document.execCommand("copy"))
        return notice("Select the text and use your keyboard to copy it.");
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }
  async function download(kind) {
    setMenu(false);
    const name = file.name.replace(/\.[^.]+$/, "") + "." + kind;
    if (kind === "pdf") return window.print();
    if (kind === "docx") {
      try {
        const r = await fetch("docx", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        if (!r.ok) throw Error("Export failed");
        save(await r.blob(), name);
      } catch {
        notice("Could not export DOCX. Try TXT or copy the text.");
      }
      return;
    }
    const json = kind === "json";
    save(
      new Blob(
        [
          json
            ? JSON.stringify({ original: result?.data, edited: text }, null, 2)
            : text,
        ],
        { type: json ? "application/json" : "text/plain;charset=utf-8" },
      ),
      name,
    );
  }
  return (
    <>
      <main className="reader">
        <div className="row titlebar">
          <div className="filename">
            <button
              onClick={leave}
              title="New document"
              aria-label="New document"
            >
              <ArrowLeft />
            </button>
            <div>
              <h1 title={file.name}>{file.name}</h1>
              <div className="sub">
                {sizes(file.size)}
                {result ? " · " + lines.length + " lines" : ""}
              </div>
            </div>
          </div>
          <div className="actions">
            <Options
              value={language}
              label="Language"
              options={languages}
              icon={Languages}
              onChange={setLanguage}
              disabled={busy}
            />
            <Options
              value={layout}
              label="Layout"
              options={{ page: "Page", line: "Single line" }}
              icon={Rows3}
              onChange={setLayout}
              disabled={busy}
            />
            <button className="primary" disabled={busy} onClick={run}>
              {busy ? <LoaderCircle className="spin" /> : <ScanLine />}
              {busy ? "Reading…" : result ? "Read again" : "Transcribe"}
            </button>
          </div>
        </div>
        {changed && (
          <p className="hint">Select Read again to apply the new settings.</p>
        )}
        <div className="panes">
          <section>
            <div className="row paneTitle">
              <h2>{pdf ? <FileText /> : <Picture />}Original</h2>
              {!pdf && (
                <div className="tools">
                  <button
                    title="Zoom out"
                    disabled={zoom <= 50}
                    onClick={() => setZoom(zoom - 25)}
                  >
                    <Minus />
                  </button>
                  <small>{zoom}%</small>
                  <button
                    title="Zoom in"
                    disabled={zoom >= 300}
                    onClick={() => setZoom(zoom + 25)}
                  >
                    <Plus />
                  </button>
                  <button title="Fit image" onClick={() => setZoom(100)}>
                    <Maximize />
                  </button>
                </div>
              )}
            </div>
            <div className="canvas">
              {pdf ? (
                <object type="application/pdf" data={url}>
                  <a href={url} target="_blank" rel="noreferrer">
                    Open PDF
                  </a>
                </object>
              ) : (
                <img
                  style={{ width: zoom + "%", height: zoom + "%" }}
                  src={url}
                  alt="Original handwriting"
                />
              )}
            </div>
          </section>
          <section>
            <div className="row paneTitle">
              <div className="tabs">
                <button
                  className={!review ? "active" : ""}
                  onClick={() => setReview(false)}
                >
                  Text
                </button>
                <button
                  disabled={!result || busy}
                  className={review ? "active" : ""}
                  onClick={() => setReview(true)}
                >
                  Line review
                </button>
              </div>
              <div className="tools">
                <button
                  title="Restore original text"
                  disabled={busy || !result || text === result?.data.text}
                  onClick={() => {
                    if (
                      confirm(
                        "Discard edits and restore the original transcription?",
                      )
                    ) {
                      edit(result.data.text);
                      setReview(false);
                    }
                  }}
                >
                  <Undo2 />
                </button>
                <button
                  disabled={!text || busy}
                  title="Copy text"
                  onClick={copy}
                >
                  {copied ? <Check /> : <Copy />}
                  {copied ? "Copied" : "Copy"}
                </button>
              </div>
            </div>
            {busy ? (
              <div className="empty">
                <LoaderCircle className="spin" />
                <strong>Reading handwriting…</strong>
                <p>The first request may take a moment to load the model.</p>
                <button onClick={() => abort.current?.abort()}>Cancel</button>
              </div>
            ) : review ? (
              <div className="review">
                {item.reference && (
                  <aside>
                    <small>Sample reference</small>
                    <div>{item.reference}</div>
                  </aside>
                )}
                <p>
                  Original predictions · highlighted scores are below 75%. Check
                  all lines before exporting.
                </p>
                {lines.map((l, i) => (
                  <div key={i} className={l.score < 0.75 ? "weak" : ""}>
                    <small>
                      Page {l.page} · {languages[l.lang]} ·{" "}
                      {Math.round(l.score * 100)}%
                    </small>
                    <div>{l.text || "No text"}</div>
                  </div>
                ))}
              </div>
            ) : !result ? (
              <div className="empty">
                <Type />
                <strong>Ready to transcribe</strong>
                <p>Check the language and layout, then select Transcribe.</p>
              </div>
            ) : (
              <textarea
                aria-label="Transcription"
                ref={editor}
                value={text}
                onChange={(e) => edit(e.target.value)}
                placeholder="Enter or correct text here…"
                spellCheck="false"
              />
            )}
            <div className="row bottom">
              <span>
                {text.trim() ? text.trim().split(/\s+/).length : 0} words ·{" "}
                {Array.from(text).length} characters
              </span>
              <div ref={exportBox} className="export">
                <button
                  className="primary"
                  disabled={busy || !text}
                  onClick={() => setMenu(!menu)}
                  aria-expanded={menu}
                >
                  <Download />
                  Export
                  <ChevronDown />
                </button>
                {menu && (
                  <div className="menu">
                    {formats.map((k) => (
                      <button key={k} onClick={() => download(k)}>
                        {k === "pdf" ? <Printer /> : <FileText />}
                        {
                          {
                            txt: "Plain text (.txt)",
                            docx: "Word (.docx)",
                            json: "JSON (.json)",
                            pdf: "Print / PDF",
                          }[k]
                        }
                      </button>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </section>
        </div>
      </main>
      <div className="print">{text}</div>
    </>
  );
}
function App() {
  const [item, setItem] = useState(null),
    [help, setHelp] = useState(false),
    [problem, notice] = useState(""),
    [busy, setBusy] = useState(false);
  const input = useRef(null),
    dirty = useRef(false);
  useEffect(
    () => () => {
      if (item) URL.revokeObjectURL(item.url);
    },
    [item],
  );
  useEffect(() => {
    function paste(e) {
      if (!item && !help && e.clipboardData.files.length)
        receive(e.clipboardData.files[0]);
    }
    function warn(e) {
      if (dirty.current) {
        e.preventDefault();
        e.returnValue = true;
      }
    }
    document.addEventListener("paste", paste);
    window.addEventListener("beforeunload", warn);
    return () => {
      document.removeEventListener("paste", paste);
      window.removeEventListener("beforeunload", warn);
    };
  }, [item, help]);
  function leave() {
    if (
      dirty.current &&
      !confirm("Leave this document? Unsaved edits will be lost.")
    )
      return;
    dirty.current = false;
    setItem(null);
    notice("");
  }
  function receive(file, example) {
    if (!file) return;
    if (
      !/\.(jpe?g|webp|png|pdf)$/i.test(file.name) &&
      !["image/png", "image/jpeg", "image/webp", "application/pdf"].includes(
        file.type,
      )
    )
      return notice("Use a JPG, PNG, WebP or PDF file.");
    if (file.size > 15 * 1024 * 1024)
      return notice("That file exceeds 15 MB. Choose a smaller file.");
    notice("");
    setItem({
      file,
      url: URL.createObjectURL(file),
      lang: example?.id || "en",
      layout: example?.layout || "page",
      auto: !!example,
      reference: example?.reference,
    });
  }
  async function sample(s) {
    setBusy(true);
    try {
      const r = await fetch("./assets/" + s.id + ".jpg");
      if (!r.ok) throw Error();
      receive(
        new File([await r.blob()], s.name + ".jpg", { type: "image/jpeg" }),
        s,
      );
    } catch {
      notice("Sample unavailable. Try uploading your own image.");
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <header>
        <div className="row">
          <button aria-label="Inkline home" onClick={leave}>
            <Logo />
          </button>
          <button className="helpBtn" onClick={() => setHelp(true)}>
            <CircleHelp />
            How it works
          </button>
        </div>
      </header>
      <input
        ref={input}
        type="file"
        hidden
        accept="image/jpeg,image/png,image/webp,application/pdf"
        onChange={(e) => {
          receive(e.target.files[0]);
          e.target.value = "";
        }}
      />
      {item ? (
        <Reader item={item} leave={leave} notice={notice} dirty={dirty} />
      ) : (
        <Start
          choose={() => !busy && input.current.click()}
          receive={receive}
          sample={sample}
          busy={busy}
        />
      )}
      {problem && (
        <div role="alert">
          <CircleAlert />
          {problem}
          <button aria-label="Dismiss" onClick={() => notice("")}>
            <X />
          </button>
        </div>
      )}
      {help && <Help close={() => setHelp(false)} />}
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
