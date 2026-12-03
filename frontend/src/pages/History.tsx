import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Download, Pencil, Search, Trash2 } from "lucide-react";
import { Link } from "wouter";
import LatticeLoader from "@/components/lattice-loader/LatticeLoader";
import { Layout } from "@/components/layout";
import { checkName, deleteStudy, download, fetchStatus, fetchStudies, measurementsCsv, ModelStatus, REGIONS, Study, StudyPage, updateStudy } from "@/features/lesion";

const when = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const FIELD = "w-full rounded-lg border bg-card px-3 py-2 text-sm";

function StudyCard({ study, onSaved, onDelete }: { study: Study; onSaved: (study: Study) => void; onDelete: () => void }) {
  const [editing, setEditing] = useState(false);
  const [label, setLabel] = useState(study.label);
  const [note, setNote] = useState(study.note);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const warnings = study.input_checks.filter((item) => item.status === "warning");

  function edit() {
    setLabel(study.label);
    setNote(study.note);
    setError("");
    setEditing(true);
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError("");
    try {
      onSaved(await updateStudy(study.id, { label, note }));
      setEditing(false);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The changes were not saved.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <li className="panel panel-glide p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="break-words font-bold">{study.label}</h2>
          <p className="text-[13px] text-muted-foreground">{when(study.created)}. Model from epoch {study.epoch}.</p>
        </div>
        <div className="flex gap-2">
          <button type="button" className="button-secondary !min-h-9" onClick={() => download(new Blob([measurementsCsv(study)], { type: "text/csv" }), `${study.label}-measurements.csv`)}><Download aria-hidden className="size-4" /> CSV</button>
          <button type="button" aria-label={`Rename or add a note to ${study.label}`} aria-expanded={editing} title="Rename or add a note" className="button-secondary !min-h-9 !px-3" onClick={() => (editing ? setEditing(false) : edit())}><Pencil aria-hidden className="size-4" /></button>
          <button type="button" aria-label={`Delete ${study.label}`} title="Delete" className="button-secondary !min-h-9 !px-3" onClick={onDelete}><Trash2 aria-hidden className="size-4" /></button>
        </div>
      </div>

      {editing ? (
        <form onSubmit={save} className="mt-4 flex flex-col gap-3">
          <label className="text-[13px] text-muted-foreground">Study name<input required maxLength={80} value={label} onChange={(event) => setLabel(event.target.value)} className={`${FIELD} mt-1 text-foreground`} /></label>
          <label className="text-[13px] text-muted-foreground">Note<textarea maxLength={2000} rows={3} value={note} onChange={(event) => setNote(event.target.value)} className={`${FIELD} mt-1 text-foreground`} /></label>
          {error && <p role="alert" className="text-[13px] text-warning">{error}</p>}
          <div className="flex gap-2">
            <button type="submit" disabled={saving} className="button-primary !min-h-9">{saving ? "Saving" : "Save changes"}</button>
            <button type="button" disabled={saving} className="button-secondary !min-h-9" onClick={() => setEditing(false)}>Cancel</button>
          </div>
        </form>
      ) : study.note && <p className="mt-3 whitespace-pre-wrap break-words text-sm">{study.note}</p>}

      <dl className="mt-4 grid gap-4 sm:grid-cols-3">
        {REGIONS.map(({ key, name }) => (
          <div key={key}><dt className="text-[13px] text-muted-foreground">{name}</dt><dd className="text-2xl font-bold tracking-tight">{study.measurements[key].volume_ml.toFixed(1)} <span className="text-sm font-normal text-muted-foreground">mL</span></dd></div>
        ))}
      </dl>
      {warnings.length > 0 && (
        <details className="mt-4 text-[13px]">
          <summary className="cursor-pointer text-warning"><AlertTriangle aria-hidden className="mr-2 inline size-4" />{warnings.length === 1 ? "1 input warning" : `${warnings.length} input warnings`}</summary>
          <ul className="mt-2 space-y-1">{warnings.map((item) => <li key={item.check}><strong className="font-medium">{checkName(item.check)}.</strong> <span className="text-muted-foreground">{item.detail}</span></li>)}</ul>
        </details>
      )}
    </li>
  );
}

export default function History() {
  const [status, setStatus] = useState<ModelStatus>("checking");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState<StudyPage | null>(null);
  const [error, setError] = useState("");
  const latest = useRef(0);

  /** Offset 0 replaces the list; a later offset adds to it. Slow answers to old searches are ignored. */
  const load = useCallback(async (text: string, offset: number) => {
    const turn = ++latest.current;
    setError("");
    try {
      const next = await fetchStudies(text, offset);
      if (turn !== latest.current) return;
      setPage((current) => ({ total: next.total, items: offset ? [...(current?.items ?? []), ...next.items] : next.items }));
    } catch (cause) {
      if (turn === latest.current) setError(cause instanceof Error ? cause.message : "The history could not be loaded.");
    }
  }, []);

  const refresh = useCallback(() => { setStatus("checking"); void fetchStatus().then(setStatus); void load(search, 0); }, [load, search]);
  useEffect(() => { void fetchStatus().then(setStatus); }, []);
  useEffect(() => {
    const timer = setTimeout(() => void load(search, 0), search ? 250 : 0);
    return () => clearTimeout(timer);
  }, [load, search]);

  async function remove(study: Study) {
    if (!window.confirm(`Delete the analysis of ${study.label} from ${when(study.created)}?`)) return;
    try {
      await deleteStudy(study.id);
      await load(search, 0);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The analysis was not deleted.");
    }
  }

  const saved = (study: Study) => setPage((current) => current && { ...current, items: current.items.map((item) => (item.id === study.id ? study : item)) });

  return (
    <Layout status={status} onRefresh={refresh}>
      <div className="mx-auto flex w-full max-w-[960px] flex-col gap-6 px-4 py-8 sm:px-6 sm:py-12">
        <div>
          <h1 className="text-2xl font-bold tracking-tight sm:text-4xl">Analysis history</h1>
          <p className="mt-2 text-muted-foreground">Measurements and notes saved on your analysis server. Scans and masks are not kept.</p>
        </div>
        {page && (page.total > 0 || search) && (
          <label className="relative block">
            <span className="sr-only">Search names and notes</span>
            <Search aria-hidden className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
            <input type="search" maxLength={80} value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search names and notes" className={`${FIELD} !min-h-11 !pl-10`} />
          </label>
        )}
        {error && <p role="alert" className="text-sm text-warning">{error}</p>}
        {!page && !error && <LatticeLoader label="Loading history" pattern="ripple" cellSize={5} gap={2} fontSize={14} color="hsl(var(--primary))" />}
        {page?.total === 0 && (search
          ? <p className="text-muted-foreground">No study name or note contains “{search}”.</p>
          : (
            <div className="panel flex flex-col items-center gap-4 px-6 py-16 text-center">
              <p className="text-muted-foreground">No analyses yet. Each study you analyze appears here.</p>
              <Link href="/review" className="button-primary">Analyze a study</Link>
            </div>
          ))}
        <ul className="flex flex-col gap-3">
          {page?.items.map((study) => <StudyCard key={study.id} study={study} onSaved={saved} onDelete={() => remove(study)} />)}
        </ul>
        {page && page.items.length < page.total && (
          <button type="button" className="button-secondary self-center" onClick={() => load(search, page.items.length)}>Show more ({page.total - page.items.length} left)</button>
        )}
      </div>
    </Layout>
  );
}
