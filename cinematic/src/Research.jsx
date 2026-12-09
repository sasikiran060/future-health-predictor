import React, {useEffect, useState} from 'react';
import {filterRules} from './science.mjs';

const url = path => import.meta.env.BASE_URL + 'research/' + path;
const labels = ['Knowledge discovery','Preprocessing','Warehouse & OLAP','Frequent patterns','Classification','Clustering','Applications & ethics'];
const notebooks = ['00-kdd','01-preprocessing','02-olap','03-patterns','04-classification','05-clustering','06-applications'];
const percent = n => (100 * n).toFixed(1) + '%';

function Table({rows, caption}) {
  if (!rows.length) return <p>No rows meet these thresholds.</p>;
  const columns = Object.keys(rows[0]);
  return <div className="table-scroll" tabIndex={0}><table>
    <caption>{caption}</caption>
    <thead><tr>{columns.map(key => <th scope="col" key={key}>{key}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{columns.map(key =>
      <td key={key}>{Array.isArray(row[key]) ? row[key].join(', ') : row[key] ?? '—'}</td>)}</tr>)}</tbody>
  </table></div>;
}

function Bars({data, caption, max}) {
  const scale = max || Math.max(1, ...data.map(([, value]) => value));
  return <figure className="bar-chart">
    <figcaption>{caption}</figcaption>
    {data.map(([label, value]) => <div className="bar-row" key={label}>
      <span>{label}</span><span className="bar-track"><i style={{width: percent(value / scale)}}/></span>
      <strong>{Number.isInteger(value) ? value : value.toFixed(3)}</strong>
    </div>)}
  </figure>;
}

function Plot({name, alt}) {
  return <img className="science-plot" loading="lazy" src={url('results/' + name + '.png')} alt={alt}/>;
}

export default function Research() {
  const [data,setData] = useState(null);
  const [error,setError] = useState(false);
  const [module,setModule] = useState(0);
  const [query,setQuery] = useState('cube');
  const [support,setSupport] = useState(.1);
  const [confidence,setConfidence] = useState(.6);
  const [cluster,setCluster] = useState('K-Means');
  useEffect(() => {
    const abort = new AbortController();
    const read = async filename => {
      const result = await fetch(url('results/' + filename), {signal: abort.signal});
      if (!result.ok) throw Error('Aggregate file unavailable');
      return result.json();
    };
    Promise.all([read('study.json'), read('warehouse.json')]).then(([study, warehouse]) => {
      if (study.sha256 !== warehouse.sha256) throw Error('Research cohorts differ');
      setData({study, warehouse});
    }).catch(e => { if (e.name !== 'AbortError') setError(true); });
    return () => abort.abort();
  }, []);
  if (error) return <p role="alert">Verified research files are unavailable. <a href={url('REPORT.md')}>Read the academic report</a>.</p>;
  if (!data) return <p role="status">Loading verified aggregates…</p>;
  const {study, warehouse} = data;
  const models = Object.entries(study.classification.models);
  const filtered = filterRules(study.patterns.rules, support, confidence);
  const streamlit = import.meta.env.VITE_STREAMLIT_URL || 'http://localhost:8501/';
  return <>
    <div className="lab-links">
      <a className="action" href={streamlit} target="_blank" rel="noreferrer">Open Streamlit research app</a>
      <a href={url('DATA.md')}>Datasets</a>
      <a href={url('REPORT.md')}>Report</a>
      <a href={url('coverage.md')}>Syllabus coverage</a>
      <a href={url('notebooks/end-to-end.ipynb')} download>Consolidated notebook</a>
    </div>
    <nav className="module-nav" aria-label="Data mining modules">{labels.map((name,i) =>
      <button key={name} aria-pressed={i === module} onClick={() => setModule(i)}>{name}</button>)}</nav>
    <article className="lab-content">
      <div className="lab-heading"><h3>{labels[module]}</h3><a href={url('notebooks/' + notebooks[module] + '.ipynb')} download>Module notebook</a></div>
      {module === 0 && <>
        <p>Clean and validate sources, integrate records, select and transform measurements, discover patterns, evaluate results, and communicate findings.</p>
        <Bars caption="Cleveland preparation" data={[
          ['Source rows', study.preprocessing.source_shape[0]], ['Distinct predictor rows', study.preprocessing.selected_shape[0]],
          ['Development rows', study.classification.train_rows], ['Held-out rows', study.classification.test_rows],
        ]}/>
        <p className="note">Cleveland is a historical referral cohort. NHANES demographics in the notebook describe the interview sample.</p>
      </>}
      {module === 1 && <>
        <Bars caption="Source missing values by field" data={Object.entries(study.preprocessing.missing).filter(([, n]) => n > 0)}/>
        <p>Training partitions determine encoders, scalers, bins, and selected features. Held-out rows remain separate.</p>
        <Plot name="preprocessing" alt="Cleveland distribution, box plot, scatter plot and numeric correlation heatmap"/>
      </>}
      {module === 2 && <>
        <p>One visit fact per Cleveland record, with age and chest pain dimensions in the Spark Hive catalog.</p>
        <label className="field">OLAP query
          <select value={query} onChange={e => setQuery(e.target.value)}>{Object.keys(warehouse.queries).map(name => <option key={name}>{name}</option>)}</select>
        </label>
        <pre><code>{warehouse.queries[query]}</code></pre>
        <Table caption="Executed Spark SQL output" rows={warehouse.aggregates[query]}/>
      </>}
      {module === 3 && <>
        <p>Apriori and Spark FP-Growth matched {warehouse.fp_growth.matched_itemsets} itemsets at 10% support. Patterns describe co-occurrence within the cohort.</p>
        <div className="thresholds">
          <label>Minimum support <output>{percent(support)}</output><input type="range" min=".1" max="1" step=".01"
            aria-label="Minimum support" value={support} onChange={e => setSupport(Number(e.target.value))}/></label>
          <label>Minimum confidence <output>{percent(confidence)}</output><input type="range" min="0" max="1" step=".01"
            aria-label="Minimum confidence" value={confidence} onChange={e => setConfidence(Number(e.target.value))}/></label>
        </div>
        <Table caption={`${filtered.length} qualifying rules · up to 20 shown`} rows={filtered.slice(0,20).map(rule => ({
          Antecedent: rule.antecedent, Consequent: rule.consequent, Count: rule.count,
          Support: percent(rule.support), Confidence: percent(rule.confidence), Lift: rule.lift.toFixed(2),
        }))}/>
      </>}
      {module === 4 && <>
        <p>Five-fold development validation selected {study.classification.selected}. Final evaluation used {study.classification.test_rows} held-out records.</p>
        <Bars caption="Held-out average precision" data={models.map(([name, m]) => [name, m.pr_auc_average_precision])} max={1}/>
        <Table caption="Held-out evaluation at the documented thresholds" rows={models.map(([name, m]) => ({
          Model:name, 'ROC-AUC':m.roc_auc.toFixed(3), Accuracy:percent(m.accuracy), 'F1':m.f1.toFixed(3),
          Specificity:percent(m.specificity), 'CV average precision':m.cv_ap_mean.toFixed(3),
        }))}/>
        <Plot name="classification" alt="Held-out receiver operating characteristic and precision–recall curves"/>
      </>}
      {module === 5 && <>
        <label className="field">Clustering algorithm
          <select value={cluster} onChange={e => setCluster(e.target.value)}>
            {Object.keys(study.exploration.clusters).map(name => <option key={name}>{name}</option>)}
          </select>
        </label>
        <Bars caption={`${cluster} cluster sizes`} data={Object.entries(study.exploration.clusters[cluster].counts)
          .map(([key, n]) => [key === '-1' ? 'Noise' : 'Cluster ' + key, n])}/>
        <Plot name="clustering" alt="PCA views of the three cluster assignments, K-Means elbow chart and Ward dendrogram"/>
      </>}
      {module === 6 && <>
        <Bars caption="Records flagged by outlier method" data={Object.entries(study.exploration.outlier_counts)}/>
        <h4>Educational recommendation example</h4>
        <p>Verified results for the query “blood pressure measurement” using text similarity.</p>
        <ul>{study.education.map(item => <li key={item.url}>
          <a href={item.url}>{item.title}</a> · cosine similarity {item.cosine_similarity.toFixed(3)}
        </li>)}</ul>
        <h4>Research ethics</h4>
        <p>Use public data and aggregate displays. Check cohort bias and data provenance before drawing conclusions. Outlier flags can represent valid observations. This historical cohort cannot establish prospective risk.</p>
      </>}
    </article>
  </>;
}
