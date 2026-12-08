using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection.Metadata;
using System.Text.RegularExpressions;
using System.Xml.Linq;
using WordFrequency;
     
namespace WordFrequency
{ 
    class Document
    {
        public string Id { get; set; } = "";
        public string Folder { get; set; } = "";
        public List<string> Topics { get; set; } = new List<string>();
        public Dictionary<string, int> WordFrequencies { get; set; } = new Dictionary<string, int>();
        public List<string> StemmedWords { get; set; } = new List<string>();
    }
    internal class Program
    {

        static void SalveazaFisierSelectat(string outputPath, List<string> atributeSelectate,
                                   Dictionary<string, int> newWordToIndex,
                                   Dictionary<string, double> gains, List<Document> subset)
        {
            using (StreamWriter writer = new StreamWriter(outputPath))
            {
                foreach (string cuvant in atributeSelectate)
                {
                    writer.WriteLine($"@attribute {cuvant} {gains[cuvant]:F6}");
                }

                writer.WriteLine("@data");

                foreach (var doc in subset)
                {
                    var elementeVector = doc.WordFrequencies
                        .Where(kv => newWordToIndex.ContainsKey(kv.Key))
                        .Select(kv => new { Index = newWordToIndex[kv.Key], Frecventa = kv.Value })
                        .OrderBy(x => x.Index)
                        .Select(x => $"{x.Index}:{x.Frecventa}");

                    string vectorRar = string.Join(" ", elementeVector);
                    string claseTopics = doc.Topics.Count > 0 ? string.Join(" ", doc.Topics) : "none";

                    writer.WriteLine($"{doc.Id} # {vectorRar} # {claseTopics}");
                }
            }
        }
        static void SalveazaFisierCuGain(string outputPath, List<string> cuvinteSortate,
                                 Dictionary<string, int> vocabularIndex,
                                 Dictionary<string, double> gains, List<Document> documente)
        {
            using (StreamWriter writer = new StreamWriter(outputPath))
            {
                foreach (string cuvant in cuvinteSortate)
                {
                    writer.WriteLine($"@attribute {cuvant} {gains[cuvant]:F6}");
                }

                writer.WriteLine("@data");

                foreach (var doc in documente)
                {
                    var elementeVector = doc.WordFrequencies
                        .Select(kv => new { Index = vocabularIndex[kv.Key], Frecventa = kv.Value })
                        .OrderBy(x => x.Index)
                        .Select(x => $"{x.Index}:{x.Frecventa}");

                    string vectorRar = string.Join(" ", elementeVector);
                    string claseTopics = doc.Topics.Count > 0 ? string.Join(" ", doc.Topics) : "none";

                    writer.WriteLine($"{doc.Id} # {vectorRar} # {claseTopics} # {doc.Folder}");
                }
            }
        }
        static double CalculeazaEntropie(List<Document> documenteSubset)
        {
            if (documenteSubset.Count == 0) return 0.0;

            var frecventeClase = documenteSubset
                .Select(d => d.Topics.Count > 0 ? string.Join(" ", d.Topics) : "UNK")
                .GroupBy(clasa => clasa)
                .ToDictionary(g => g.Key, g => g.Count());

            double total = documenteSubset.Count;
            double entropie = 0.0;

            foreach (var count in frecventeClase.Values)
            {
                double p = (double)count / total;
                if (p > 0) entropie -= p * Math.Log2(p);
            }

            return entropie;
        }
        static void Main(string[] args)
        {
            Console.WriteLine("INCARCARE STOPWORDS");

            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string stopwordsPath = Path.Combine(baseDir, "stopwords.txt");

            if (!File.Exists(stopwordsPath))
            {
                string projectDir = Directory.GetParent(baseDir)!.Parent!.Parent!.FullName;
                stopwordsPath = Path.Combine(projectDir, "stopwords.txt");
            }

            string projectFolder = AppDomain.CurrentDomain.BaseDirectory;
            while (!Directory.Exists(Path.Combine(projectFolder, "Training")) && Directory.GetParent(projectFolder) != null)
            {
                projectFolder = Directory.GetParent(projectFolder)!.FullName;
            }
            string trainingPath = Path.Combine(projectFolder, "Training");
            string testingPath = Path.Combine(projectFolder, "Testing");
            string outputPath = Path.Combine(projectFolder, "rezultat.txt");


            HashSet<string> stopwords = LoadStopwords(stopwordsPath);
            Console.WriteLine($"Numar total de stopwords incarcate: {stopwords.Count}");

            PorterStemmer stemmer = new PorterStemmer();

            List<Document> documents = new List<Document>();
            HashSet<string> dictionarGlobal = new HashSet<string>();

            ProceseazaFolder(trainingPath, "Training", stopwords, stemmer, documents, dictionarGlobal);
            ProceseazaFolder(testingPath, "Testing", stopwords, stemmer, documents, dictionarGlobal);

            Console.WriteLine($"\nDocumente procesate in total: {documents.Count}");
            Console.WriteLine($"Numar total de cuvinte unice in dictionarul global: {dictionarGlobal.Count}");

            List<string> cuvinteSortate = dictionarGlobal.OrderBy(c => c).ToList();
            Dictionary<string, int> vocabularIndex = new Dictionary<string, int>();

            for (int i = 0; i < cuvinteSortate.Count; i++)
            {
                vocabularIndex[cuvinteSortate[i]] = i;
            }

        
            SalveazaFisier(outputPath, cuvinteSortate, vocabularIndex, documents);

            Console.WriteLine("\n--- Calculare Entropie ---");
            double entropieTotala = CalculeazaEntropie(documents);
            Console.WriteLine($"Entropia totala S: {entropieTotala:F4}");

            var docTraining = documents.Where(d => d.Folder == "Training").ToList();
            var docTesting = documents.Where(d => d.Folder == "Testing").ToList();

            double entropieTraining = CalculeazaEntropie(docTraining);
            double entropieTesting = CalculeazaEntropie(docTesting);

            Console.WriteLine($"Entropia Training ({docTraining.Count} doc): {entropieTraining:F4}");
            Console.WriteLine($"Entropia Testing ({docTesting.Count} doc): {entropieTesting:F4}");

            Console.WriteLine("\nCalculare Castig Informational");
            Dictionary<string, double> gains = new Dictionary<string, double>();

            for (int i = 0; i < cuvinteSortate.Count; i++)
            {
                string cuvant = cuvinteSortate[i];

                var sPrezent = documents.Where(d => d.WordFrequencies.ContainsKey(cuvant)).ToList();
                var sAbsent = documents.Where(d => !d.WordFrequencies.ContainsKey(cuvant)).ToList();

                double pPrezent = (double)sPrezent.Count / documents.Count;
                double pAbsent = (double)sAbsent.Count / documents.Count;

                double ePrezent = CalculeazaEntropie(sPrezent);
                double eAbsent = CalculeazaEntropie(sAbsent);

                double gain = entropieTotala - (pAbsent * eAbsent) - (pPrezent * ePrezent);
                gains[cuvant] = gain < 0 ? 0 : gain;
            }

            var maxGainEntry = gains.OrderByDescending(kvp => kvp.Value).First();
            var minGainEntry = gains.OrderBy(kvp => kvp.Value).First();

            Console.WriteLine($"Min Gain: {minGainEntry.Value:F6} (cuvant: '{minGainEntry.Key}')");
            Console.WriteLine($"Max Gain: {maxGainEntry.Value:F6} (cuvant: '{maxGainEntry.Key}')");

            string outputPathGain = Path.Combine(projectFolder, "dataset_cu_gain.txt");
            SalveazaFisierCuGain(outputPathGain, cuvinteSortate, vocabularIndex, gains, documents);
            Console.WriteLine($"Fisierul dataset_cu_gain.txt a fost creat.");

            Console.WriteLine("\n Selectia Atributelor ");

            double pragIG = 0.5;
            var atributeSelectate = cuvinteSortate
                .Where(word => gains[word] >= pragIG)
                .ToList();

            Console.WriteLine($"Atribute selectate (IG >= {pragIG}): {atributeSelectate.Count} din {cuvinteSortate.Count}");

            var newWordToIndex = atributeSelectate
                .Select((word, index) => new { word, index })
                .ToDictionary(item => item.word, item => item.index);

            string trainOutputPath = Path.Combine(projectFolder, "dataset_training_selectat.txt");
            string testOutputPath = Path.Combine(projectFolder, "dataset_testing_selectat.txt");

            SalveazaFisierSelectat(trainOutputPath, atributeSelectate, newWordToIndex, gains, docTraining);
            SalveazaFisierSelectat(testOutputPath, atributeSelectate, newWordToIndex, gains, docTesting);

            Console.WriteLine("Fisierele dataset_training_selectat.txt si dataset_testing_selectat.txt au fost generate cu succes!");

            Console.WriteLine($"Gata! Fisierul a fost creat la:\n{outputPath}");
            
            Console.ReadKey();

        }

        static HashSet<string> LoadStopwords(string path)
        {
            HashSet<string> words = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            if (!File.Exists(path))
            {
                Console.WriteLine($"[EROARE] Fisierul nu a fost gasit la calea:\n{path}");
                return words;
            }

            foreach (string line in File.ReadAllLines(path))
            {
                string trimmed = line.Trim();
                if (!string.IsNullOrEmpty(trimmed))
                {
                    words.Add(trimmed);
                }
            }

            return words;
        }

        static void ProceseazaFolder(string folderPath, string tipFolder, HashSet<string> stopwords, PorterStemmer stemmer, List<Document> listaDocumente, HashSet<string> dictionarGlobal)
        {
            if (!Directory.Exists(folderPath))
            {
                Console.WriteLine($"[EROARE] Folderul nu a fost gasit la calea:\n{folderPath}");
                return;
            }

            string[] fisiere = Directory.GetFiles(folderPath, "*.*", SearchOption.AllDirectories)
                            .Where(f => f.EndsWith(".xml", StringComparison.OrdinalIgnoreCase))
                            .ToArray();

            Console.WriteLine($"Se proceseaza {fisiere.Length} fisiere din {tipFolder}...");

            foreach (string fisier in fisiere)
            {
                Document doc = ProceseazaFisierXml(fisier, tipFolder, stopwords, stemmer, dictionarGlobal);

                if (doc != null)
                {
                    listaDocumente.Add(doc);
                }
            }
        }

        static Document ProceseazaFisierXml(string fisierPath, string tipFolder, HashSet<string> stopwords,
                                            PorterStemmer stemmer, HashSet<string> dictionarGlobal)
        {
            try
            {
                XDocument xml = XDocument.Load(fisierPath);
                var root = xml.Root;
                if (root == null) return null;

                Document doc = new Document
                {
                    Id = Path.GetFileNameWithoutExtension(fisierPath),
                    Folder = tipFolder
                };

                string titlu = root.Element("title")?.Value ?? "";
                string continut = "";

                var textNode = root.Element("text");

                if (textNode != null)
                {
                    continut = string.Join(" ", textNode.Elements("p").Select(p => p.Value));
                }

                string textComplet = titlu + " " + continut;

                var topicsNode = root.Descendants()
                     .FirstOrDefault(x => x.Name.LocalName == "codes" &&
                                         (string?)x.Attribute("class") == "bip:topics:1.0");

                if (topicsNode != null)
                {
                    doc.Topics = topicsNode.Elements()
                                           .Where(e => e.Name.LocalName == "code")
                                           .Select(e => (string?)e.Attribute("code") ?? (string?)e.Attribute("value") ?? "")
                                           .Where(v => !string.IsNullOrEmpty(v))
                                           .ToList();
                }

                string doarLitere = Regex.Replace(textComplet.ToLower(), @"[^a-z]+", " ");
                string[] cuvinteBrute = doarLitere.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);

                foreach (string cuvant in cuvinteBrute)
                {
                    if (cuvant.Length <= 2) continue;
                    if (stopwords.Contains(cuvant)) continue;

                    string radacina = stemmer.StemWord(cuvant);
                    if (string.IsNullOrEmpty(radacina)) continue;

                    doc.StemmedWords.Add(radacina);

                    if (doc.WordFrequencies.ContainsKey(radacina))
                    {
                        doc.WordFrequencies[radacina]++;
                    }
                    else
                    {
                        doc.WordFrequencies[radacina] = 1;
                    }

                    dictionarGlobal.Add(radacina);

          
                }

                return doc;
            }
            catch
            {
                return null;
            }
        }

        static void SalveazaFisier(string outputPath, List<string> cuvinteSortate,
                                   Dictionary<string, int> vocabularIndex, List<Document> documente)
        {
            using (StreamWriter writer = new StreamWriter(outputPath))
            {
                foreach (string cuvant in cuvinteSortate)
                {
                    writer.WriteLine($"@attribute {cuvant}");
                }

                writer.WriteLine("@data");

                foreach (var doc in documente)
                {
                    var elementeVector = doc.WordFrequencies
                        .Select(kv => new { Index = vocabularIndex[kv.Key], Frecventa = kv.Value })
                        .OrderBy(x => x.Index)
                        .Select(x => $"{x.Index}:{x.Frecventa}");

                    string vectorRar = string.Join(" ", elementeVector);
                    string claseTopics = doc.Topics.Count > 0 ? string.Join(" ", doc.Topics) : "none";

                    writer.WriteLine($"{doc.Id} # {vectorRar} # {claseTopics} # {doc.Folder}");

                }
            }
        }

    }
}