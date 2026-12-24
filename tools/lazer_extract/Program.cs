using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Encodings.Web;
using System.Text.Json;
using Realms;

static string FindLazerDir(string? explicitDir)
{
    if (!string.IsNullOrWhiteSpace(explicitDir))
        return explicitDir;

    var appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
    var osuAppDir = Path.Combine(appData, "osu");
    var storageIni = Path.Combine(osuAppDir, "storage.ini");
    if (File.Exists(storageIni))
    {
        foreach (var line in File.ReadAllLines(storageIni))
        {
            var trimmed = line.Trim();
            if (trimmed.StartsWith("FullPath", StringComparison.OrdinalIgnoreCase))
            {
                var parts = trimmed.Split('=', 2);
                if (parts.Length == 2)
                {
                    var p = parts[1].Trim();
                    if (!string.IsNullOrWhiteSpace(p))
                        return p;
                }
            }
        }
    }
    return osuAppDir;
}

static T? TryGet<T>(IRealmObjectBase obj, string prop)
{
    try
    {
        return obj.DynamicApi.Get<T>(prop);
    }
    catch
    {
        return default;
    }
}

string? lazerDirArg = null;
string? outPath = null;
bool onlyMania4K = true;

for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--lazer-dir" && i + 1 < args.Length)
        lazerDirArg = args[++i];
    else if (args[i] == "--out" && i + 1 < args.Length)
        outPath = args[++i];
    else if (args[i] == "--all")
        onlyMania4K = false;
}

var lazerDir = FindLazerDir(lazerDirArg);
var sourceRealm = Path.Combine(lazerDir, "client.realm");
if (!File.Exists(sourceRealm))
{
    Console.Error.WriteLine($"client.realm not found at: {sourceRealm}");
    return 1;
}

var tempDir = Path.Combine(Path.GetTempPath(), $"osu_lazer_snap_{Guid.NewGuid():N}");
Directory.CreateDirectory(tempDir);
var snapRealm = Path.Combine(tempDir, "client.realm");

try
{
    // Read-only snapshot copy so osu!lazer's live database is never touched or locked.
    using (var src = new FileStream(sourceRealm, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
    using (var dst = new FileStream(snapRealm, FileMode.Create, FileAccess.Write, FileShare.None))
    {
        src.CopyTo(dst);
    }

    var config = new RealmConfiguration(snapRealm)
    {
        IsReadOnly = true,
        IsDynamic = true,
    };

    using var realm = Realm.GetInstance(config);
    var jsonOptions = new JsonSerializerOptions
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    using StreamWriter? writer = outPath != null
        ? new StreamWriter(outPath, append: false, encoding: new System.Text.UTF8Encoding(false))
        : null;

    int setCount = 0;
    int beatmapCount = 0;

    foreach (var beatmapSet in realm.DynamicApi.All("BeatmapSet"))
    {
        var deletePending = TryGet<bool>(beatmapSet, "DeletePending");
        if (deletePending)
            continue;

        var filesList = new List<Dictionary<string, string>>();
        var filenameToHash = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        var filesProp = beatmapSet.DynamicApi.GetList<IRealmObjectBase>("Files");
        foreach (var namedFile in filesProp)
        {
            var filename = TryGet<string>(namedFile, "Filename");
            var fileObj = TryGet<IRealmObjectBase?>(namedFile, "File");
            var hash = fileObj != null ? TryGet<string>(fileObj, "Hash") : null;
            if (!string.IsNullOrEmpty(filename) && !string.IsNullOrEmpty(hash))
            {
                filesList.Add(new Dictionary<string, string>
                {
                    ["filename"] = filename,
                    ["hash"] = hash,
                });
                filenameToHash[filename] = hash;
            }
        }

        var beatmapsOut = new List<Dictionary<string, object?>>();
        var beatmapsProp = beatmapSet.DynamicApi.GetList<IRealmObjectBase>("Beatmaps");
        foreach (var bm in beatmapsProp)
        {
            var ruleset = TryGet<IRealmObjectBase?>(bm, "Ruleset");
            var rulesetOnlineId = ruleset != null ? TryGet<int>(ruleset, "OnlineID") : -1;
            var rulesetShort = ruleset != null ? TryGet<string>(ruleset, "ShortName") : null;

            var diff = TryGet<IRealmObjectBase?>(bm, "Difficulty");
            var cs = diff != null ? TryGet<float>(diff, "CircleSize") : 0f;

            if (onlyMania4K)
            {
                bool isMania = rulesetOnlineId == 3 || string.Equals(rulesetShort, "mania", StringComparison.OrdinalIgnoreCase);
                bool is4K = Math.Abs(cs - 4.0f) < 0.01f;
                if (!isMania || !is4K)
                    continue;
            }

            var meta = TryGet<IRealmObjectBase?>(bm, "Metadata");
            var author = meta != null ? TryGet<IRealmObjectBase?>(meta, "Author") : null;

            beatmapsOut.Add(new Dictionary<string, object?>
            {
                ["hash"] = TryGet<string>(bm, "Hash"),
                ["online_id"] = TryGet<int>(bm, "OnlineID"),
                ["difficulty_name"] = TryGet<string>(bm, "DifficultyName"),
                ["star_rating"] = TryGet<double>(bm, "StarRating"),
                ["bpm"] = TryGet<double>(bm, "BPM"),
                ["length_ms"] = TryGet<double>(bm, "Length"),
                ["ruleset_id"] = rulesetOnlineId,
                ["ruleset_short"] = rulesetShort,
                ["circle_size"] = cs,
                ["title"] = meta != null ? TryGet<string>(meta, "Title") : null,
                ["artist"] = meta != null ? TryGet<string>(meta, "Artist") : null,
                ["creator"] = author != null ? TryGet<string>(author, "Username") : null,
            });
        }

        if (beatmapsOut.Count == 0)
            continue;

        var setRecord = new Dictionary<string, object?>
        {
            ["set_id"] = TryGet<Guid>(beatmapSet, "ID").ToString(),
            ["online_set_id"] = TryGet<int>(beatmapSet, "OnlineID"),
            ["lazer_dir"] = lazerDir,
            ["files"] = filesList,
            ["beatmaps"] = beatmapsOut,
        };

        var line = JsonSerializer.Serialize(setRecord, jsonOptions);
        if (writer != null)
            writer.WriteLine(line);
        else
            Console.WriteLine(line);

        setCount++;
        beatmapCount += beatmapsOut.Count;
    }

    Console.Error.WriteLine($"Exported {beatmapCount} beatmaps across {setCount} beatmapsets from {lazerDir}");
    return 0;
}
finally
{
    try { Directory.Delete(tempDir, recursive: true); } catch { }
}
